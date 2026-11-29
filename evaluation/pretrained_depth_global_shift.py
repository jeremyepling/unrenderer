"""Fit a rank-preserving per-frame shift for frozen V1 depth, then score two held-out folds."""

import argparse
from collections import defaultdict
from hashlib import sha256
from inspect import unwrap
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from evaluation.calibrated_depth_pilot import (BASELINE_SHA256, CAMERA_SHA256, TRAIN_CACHE_SHA256, V1_MODEL_SHA256,
                                               check_hash, invert, load_training_cache, medians,
                                               predicted_fields, read_camera, reference_groups, score_build,
                                               substitute_depth)
from evaluation.calibrated_depth_support import CALIBRATION_SHA256, read_development_depth, read_frozen_calibration
from evaluation.camera_relative_pilot import DEVELOPMENT_SHA256, TRAIN_SHA256, cohort, common_checkpoint_settings
from evaluation.depth_prior_pilot import (SECONDARY_CACHE_SHA256, SECONDARY_RECEIPT_SHA256, depth_rows, fixed_score,
                                          report_depth, report_placement, secondary_depth, secondary_receipts)
from evaluation.material_swap import fingerprint
from evaluation.secondary_depth_check import SECONDARY_SHA256
from training.dataset import digest, frame
from unrenderer.camera_relative import build_from_centers, load_reader, patch_rays
from unrenderer.native import NativeReader


GLOBAL = "v1_global_affine"
SOURCE = "source_affine_shift"
REFERENCE = "reference_median_shift"
BIAS_QUANTILES = (0.05, 0.95)
MIN_DEPTH = 1e-6


def shift_feature(rgb_depth, global_depth, valid):
    return float(np.median(rgb_depth[valid]) - np.median(global_depth[valid]))


def fit_shift(features, targets):
    x = np.asarray(features, dtype=np.float64)
    y = np.asarray(targets, dtype=np.float64)
    if x.ndim != 1 or x.shape != y.shape or len(x) < 2 or not (np.isfinite(x).all() and np.isfinite(y).all()):
        raise ValueError("Expected finite, paired frame features and correction targets")
    centered_x = x - x.mean()
    spread = float(centered_x @ centered_x)
    unconstrained = float(centered_x @ (y - y.mean()) / spread) if spread > 1e-12 else 0.0
    slope = float(np.clip(unconstrained, 0.0, 1.0))
    intercept = float(y.mean() - slope * x.mean())
    low, high = np.quantile(y, BIAS_QUANTILES)
    return dict(intercept_blocks=intercept, slope=slope, unconstrained_slope=unconstrained,
                source_target_shift_bounds_blocks=[min(float(low), 0.0), max(float(high), 0.0)],
                loss="per-frame least squares over median signed owner-depth correction target",
                target_shift_training_quantiles=BIAS_QUANTILES)


def shifted_field(global_depth, valid, requested_shift, bounds):
    original = global_depth[valid]
    if not len(original) or not (np.isfinite(original) & (original > 0)).all() or not np.isfinite(requested_shift):
        raise ValueError("Expected finite positive V1 depths and a finite frame-wide shift")
    floor = max(bounds[0], MIN_DEPTH - float(original.min()))
    if floor > bounds[1]:
        raise ValueError("Frame-wide positive-depth floor and training shift bounds do not intersect")
    applied = float(np.clip(requested_shift, floor, bounds[1]))
    updated = original + applied
    if not (np.isfinite(updated) & (updated > 0)).all():
        raise ValueError("Frame-wide offset made a valid depth nonpositive")
    order = original.argsort(kind="stable")
    before = np.diff(original[order])
    after = np.diff(updated[order])
    if (after < 0).any() or not np.array_equal(before == 0, after == 0):
        raise ValueError("Depth shift changed an ordering or tie")
    depth = global_depth.copy()
    depth[valid] = updated
    return depth, applied


def get_maps(rgb, raw, model, reader, saved, rays, calibration):
    ids, confidence, _, rgb_depth, valid, ray, rotation = predicted_fields(rgb, model, reader, saved, rays)
    depths, _ = substitute_depth(raw, rgb_depth, valid, calibration)
    return ids, confidence, valid, ray, rotation, depths[GLOBAL], shift_feature(rgb_depth, depths[GLOBAL], valid)


def target_correction(owners, visible, camera, valid, depth):
    truth, groups = reference_groups(owners, visible, camera, valid)
    return float(np.median(truth - medians(depth, groups))), len(groups)


def fit_on_train(args, entries, model, reader, saved, rays, calibration):
    rows = []
    cache = load_training_cache(args, entries)
    for entry in entries:
        name = entry["id"]
        rgb = args.root / "frames" / name / "rgb.png"
        raw = secondary_depth(args.train_cache, entry, rgb, cache[name])
        _, _, valid, _, _, depth, feature = get_maps(rgb, raw, model, reader, saved, rays, calibration)
        # Training targets enter after the source feature and depth field are determined.
        _, owners, visible = frame(args.root, entry, "train")
        correction, count = target_correction(owners, visible, read_camera(rgb), valid, depth)
        rows.append(dict(id=name, family=entry["family"], owners=count, source_feature_blocks=feature,
                         correction_target_blocks=correction, depth_sha256=cache[name]["depth_sha256"]))
    fit = fit_shift([row["source_feature_blocks"] for row in rows], [row["correction_target_blocks"] for row in rows])
    print(f"Fitted the scalar offset on {len(rows)} frozen training frames", flush=True)
    return fit, rows


def decode(depth, ray, rotation, ids, confidence, valid, materials):
    centers = invert(ray, depth, rotation)
    if not np.array_equal((ids > 0) & np.isfinite(confidence) & np.isfinite(centers).all(-1), valid):
        raise ValueError("Depth offset changed the frozen foreground support")
    return build_from_centers(centers, ids, confidence, materials)


def winner_keys(build):
    return {(tuple(block["xyz"]), tuple(block["evidence_xy"])) for block in build["blocks"]}


def replay_fold(args, entries, split, archived, fields, load_field, model, reader, saved, rays, calibration, fit):
    results, depth_metrics = defaultdict(list), defaultdict(list)
    receipt = []
    bounds = fit["source_target_shift_bounds_blocks"]
    for entry in entries:
        name = entry["id"]
        rgb = args.root / "frames" / name / "rgb.png"
        raw = load_field(entry, rgb, fields[name])
        ids, confidence, valid, ray, rotation, depth, feature = get_maps(rgb, raw, model, reader, saved, rays, calibration)
        request = fit["intercept_blocks"] + fit["slope"] * feature
        changed, applied = shifted_field(depth, valid, request, bounds)
        depths = {GLOBAL: depth, SOURCE: changed}
        builds = {arm: decode(values, ray, rotation, ids, confidence, valid, saved["materials"])
                  for arm, values in depths.items()}

        # Both source decisions and outputs are frozen before reference labels are loaded.
        _, owners, visible = frame(args.root, entry, split)
        camera = read_camera(rgb)
        reference_request, _ = target_correction(owners, visible, camera, valid, depth)
        reference_depth, reference_applied = shifted_field(depth, valid, reference_request, bounds)
        depths[REFERENCE] = reference_depth
        builds[REFERENCE] = decode(reference_depth, ray, rotation, ids, confidence, valid, saved["materials"])
        truth = {tuple(block["xyz_world"]): block["block_id"] for block in visible.values()}

        scored = {arm: score_build(entry, build, owners, visible) for arm, build in builds.items()}
        original = scored[GLOBAL]
        registration = original["registration"]
        if {**original, "registration": list(registration)} != archived[GLOBAL][name]:
            raise ValueError(f"Archived frozen global affine control did not replay: {name}")
        if fixed_score(entry, builds[GLOBAL], owners, visible, truth, registration) != original:
            raise ValueError(f"Fixed translation disagrees on the no-op arm: {name}")
        diagnostics, owner_patches = depth_rows(depths, valid, owners, visible, camera)
        hashes = {}
        winners = {}
        original_winners = winner_keys(builds[GLOBAL])
        for arm, build in builds.items():
            results[arm, "per_arm_translation"].append(scored[arm])
            results[arm, "archived_fixed_translation"].append(fixed_score(entry, build, owners, visible, truth, registration))
            depth_metrics[arm].append((entry, *diagnostics[arm]))
            hashes[arm] = fingerprint(build)
            current = winner_keys(build)
            winners[arm] = dict(count=len(current), same_xyz_and_evidence=len(original_winners & current),
                                lost_xyz_and_evidence=len(original_winners - current),
                                gained_xyz_and_evidence=len(current - original_winners))
        receipt.append(dict(id=name, family=entry["family"], frame_sha256=entry["frame_sha256"],
                            depth_sha256=fields[name]["depth_sha256"], valid_patches=int(valid.sum()),
                            valid_patch_mask_sha256=sha256(valid.tobytes()).hexdigest(),
                            valid_photographed_patches=owner_patches, source_feature_blocks=feature,
                            source_requested_shift_blocks=request, source_applied_shift_blocks=applied,
                            reference_requested_shift_blocks=reference_request, reference_applied_shift_blocks=reference_applied,
                            build_sha256=hashes, source_winners=winners))
        print(f"Scored {name} with both registration policies", flush=True)
    return dict(producer_split=split, frames=receipt, arms={
        arm: dict(owner_depth=report_depth(rows), placement={name: report_placement(scores)
                  for (candidate, name), scores in results.items() if arm == candidate})
        for arm, rows in depth_metrics.items()})


@torch.inference_mode()
def analyze(args):
    start = perf_counter()
    torch.set_num_threads(1)
    hashes = {name: check_hash(getattr(args, name), expected) for name, expected in (
        ("train", TRAIN_SHA256), ("primary", DEVELOPMENT_SHA256), ("secondary", SECONDARY_SHA256),
        ("baseline", BASELINE_SHA256), ("challenger", CAMERA_SHA256))}
    train, primary, secondary = map(cohort, (args.train, args.primary, args.secondary))
    seen_families = set()
    for entries, expected in ((train, 48), (primary, 16), (secondary, 16)):
        families = {entry["family"] for entry in entries}
        if len(entries) != expected or seen_families & families:
            raise ValueError("Expected mutually disjoint frozen fitting and development families")
        seen_families.update(families)
    calibration, primary_archive, primary_fields = read_frozen_calibration(args.calibration)
    secondary_archive, secondary_fields = secondary_receipts(args.secondary_cache, args.secondary_control, secondary)
    baseline = torch.load(args.baseline, weights_only=True, map_location="cpu")
    reader, saved = load_reader(args.challenger)
    common_checkpoint_settings(baseline, saved, TRAIN_SHA256)
    model = NativeReader(len(saved["materials"])).eval()
    model.load_state_dict(baseline["weights"])
    rays = patch_rays(saved["size"], np.asarray(saved["intrinsic"]))
    fit, train_rows = fit_on_train(args, train, model, reader, saved, rays, calibration)

    def score_fold(entries, split, archived, fields, load_field):
        return replay_fold(args, entries, split, archived, fields, load_field, model, reader, saved, rays, calibration, fit)

    return dict(
        scope="One train-fitted per-image depth offset on already-calibrated V1 depth. No new field, pose, "
              "foreground, ray, material or confidence. Positive-depth floor and observed training bounds apply to "
              "the single shift; no subsequent per-patch clipping, ties and ordering verified.",
        source_feature="Median v4 metric depth minus median global affine V1 depth, on the identical valid mask.",
        reference_diagnostic="Use the labelled frame's median over photographed owners of true minus predicted "
                             "depth, clipped to the identical training bounds and positivity floor.",
        registration="Score each arm with its own position-only translation and separately with the archived "
                     "global-affine build's fixed translation.",
        fit=dict(**fit, frames=train_rows, positive_depth_floor_blocks=MIN_DEPTH),
        artifact_sha256=dict(**hashes, calibration=CALIBRATION_SHA256, train_cache=TRAIN_CACHE_SHA256,
                             secondary_cache=SECONDARY_CACHE_SHA256, secondary_control=SECONDARY_RECEIPT_SHA256,
                             v1_depth_model=V1_MODEL_SHA256),
        code_sha256={name: digest(Path(unwrap(operation).__code__.co_filename)) for name, operation in {
            "evaluator": analyze, "decoder": build_from_centers, "frozen_maps": predicted_fields,
            "calibration": substitute_depth, "dataset": frame, "fixed_scorer": fixed_score}.items()},
        folds=dict(primary=score_fold(primary, "train", primary_archive, primary_fields,
                                      lambda entry, rgb, field: read_development_depth(args.primary_cache, entry, rgb, field)),
                   secondary=score_fold(secondary, "validation", secondary_archive, secondary_fields,
                                        lambda entry, rgb, field: secondary_depth(args.secondary_cache, entry, rgb, field))),
        torch=str(torch.__version__), numpy=np.__version__, elapsed_seconds=perf_counter() - start,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "train", "primary", "secondary", "baseline", "challenger", "calibration", "train-cache",
                 "primary-cache", "secondary-cache", "secondary-control", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Use a fresh report path")
    result = analyze(args)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2, allow_nan=False)
        handle.write("\n")


if __name__ == "__main__":
    main()
