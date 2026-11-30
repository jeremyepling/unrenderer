"""Measure headroom from a single reference-fitted depth scalar on each frozen Front 100 image."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import torch

from evaluation import front100_pretrained_transfer as transfer
from evaluation.calibrated_depth_pilot import (
    BASELINE_SHA256, CAMERA_SHA256, check_hash, invert, medians, predicted_fields,
    reference_groups, score_build, substitute_depth,
)
from evaluation.calibrated_depth_support import CALIBRATION_SHA256, read_frozen_calibration
from evaluation.camera_relative_pilot import TRAIN_SHA256, common_checkpoint_settings
from evaluation.depth_prior_pilot import budget_filters, fixed_score
from evaluation.front100_camera_ruler import (
    MIN_POSITIVE_RULER_INVERSE_DEPTH, MODES, RULER_CLIP_BLOCKS, SNAPSHOT_SHA256, ruler_depth,
)
from evaluation.material_swap import fingerprint
from evaluation.pretrained_lattice_phase import located_sets, preservation
from evaluation.v1_hybrid_pilot import winner_support
from evaluation.wide_normal_pose import choose_wide_rotation
from training.dataset import digest
from unrenderer.camera_relative import build_from_centers, load_reader, patch_rays
from unrenderer.native import NativeReader


POSE_RECEIPT_SHA256 = "b93e669698a2cd2f6a9dbb07733c76c3ec7f9d44d526dc80e2eb12b35a21c897"
CONTROL = "wide_affine"
ORACLES = ("reference_intercept", "reference_multiplier")
ARMS = (CONTROL, *ORACLES)
DEPTH_BANDS = (("up_to_33", 0, 33), ("33_to_64", 33, 64),
               ("64_to_96", 64, 96), ("over_96", 96, np.inf))


def predict_intercept(affine, raw, valid, slope, estimate):
    smallest_inverse = float((slope * raw[valid]).min())
    guard = MIN_POSITIVE_RULER_INVERSE_DEPTH
    minimum_intercept = guard - smallest_inverse
    buffer = 8 * np.finfo(np.float64).eps * max(1., abs(minimum_intercept), abs(smallest_inverse))
    effective = float(max(estimate, minimum_intercept + buffer))
    inverse = slope * raw[valid] + effective
    near, far = RULER_CLIP_BLOCKS
    depth = ruler_depth(affine, raw, valid, slope, dict(applied=True, intercept=effective))
    return depth, dict(fitted_scalar=estimate, applied_scalar=effective, positivity_bound=minimum_intercept,
                       positivity_bound_applied=effective != estimate, clipped_near_patches=int((inverse > 1 / near).sum()),
                       clipped_far_patches=int((inverse < 1 / far).sum()))


def predict_multiplier(affine, valid, estimate):
    base = affine[valid]
    guard = MIN_POSITIVE_RULER_INVERSE_DEPTH
    if not np.isfinite(estimate) or estimate <= 0:
        raise ValueError("A depth multiplier needs a finite positive estimate")
    maximum = (1 - 8 * np.finfo(np.float64).eps) / (guard * base.max())
    effective = min(estimate, maximum)
    scaled = effective * base
    if not (np.isfinite(scaled) & (scaled > 0) & (1 / scaled > guard)).all():
        raise ValueError("Reference multiplier failed the positive inverse-depth guard")
    near, far = RULER_CLIP_BLOCKS
    depth = affine.copy()
    depth[valid] = np.clip(scaled, near, far)
    return depth, dict(fitted_scalar=estimate, applied_scalar=float(effective), positivity_bound=float(maximum),
                       positivity_bound_applied=bool(effective != estimate), clipped_near_patches=int((scaled < near).sum()),
                       clipped_far_patches=int((scaled > far).sum()))


def scalar_maps(affine, raw, valid, slope, target, groups):
    owner_raw = medians(raw, groups)
    owner_affine = medians(affine, groups)
    intercept = float(np.median(1 / target - slope * owner_raw))
    multiplier = float(np.median(target / owner_affine))
    return dict(zip(ORACLES, (predict_intercept(affine, raw, valid, slope, intercept),
                              predict_multiplier(affine, valid, multiplier)), strict=True))


def depth_errors(error):
    return dict(owners=len(error), absolute_error_sum=float(np.abs(error).sum()),
                signed_error_sum=float(error.sum()), within_half_block=int((np.abs(error) <= .5).sum()))


def summarize_depth(values):
    count = values["owners"]
    return dict(values, mean_absolute_error_blocks=transfer.ratio(values["absolute_error_sum"], count),
                mean_signed_error_blocks=transfer.ratio(values["signed_error_sum"], count))


def nearby_depth_pairs(expected):
    order = np.argsort(expected)
    depth = expected[order]
    start = np.searchsorted(depth, depth + .5, side="left")
    end = np.searchsorted(depth, depth + 1, side="right")
    length = end - start
    left = np.repeat(order, length)
    offsets = np.cumsum(length) - length
    right = order[np.arange(len(left)) + np.repeat(start - offsets, length)]
    return left, right


def report_group(rows):
    scores = {mode: {arm: transfer.report_scores([row["scores"][mode][arm] for row in rows])
                     for arm in ARMS} for mode in MODES}
    shifts = {mode: {arm: defaultdict(Counter) for arm in ORACLES} for mode in MODES}
    depth = {arm: Counter() for arm in ARMS}
    depth_bands = {arm: defaultdict(Counter) for arm in ARMS}
    local_order = {arm: Counter() for arm in ARMS}
    for row in rows:
        for mode, arms in row["paired"].items():
            for arm, fields in arms.items():
                for metric, values in fields.items():
                    shifts[mode][arm][metric].update(values)
        for arm in ARMS:
            depth[arm].update(row["owner_depth"][arm])
            for band, stats in row["owner_depth_by_range"][arm].items():
                depth_bands[arm][band].update(stats)
            local_order[arm].update(row["nearby_owner_depth_order"][arm])
    visible = sum(row["visible_blocks"] for row in rows)
    scalar_summary = {arm: dict(positivity_bound_frames=sum(row["scalars"][arm]["positivity_bound_applied"] for row in rows),
                               clipped_near_patches=sum(row["scalars"][arm]["clipped_near_patches"] for row in rows),
                               clipped_far_patches=sum(row["scalars"][arm]["clipped_far_patches"] for row in rows))
                      for arm in ORACLES}
    return dict(frames=len(rows), scores=scores, paired=shifts,
                depth={arm: summarize_depth(stats) for arm, stats in depth.items()},
                owner_depth_by_range={arm: {band: summarize_depth(stats) for band, stats in bands.items()}
                                      for arm, bands in depth_bands.items()},
                nearby_owner_depth_order={arm: dict(stats, accuracy=transfer.ratio(stats["correct"], stats["pairs"]))
                                          for arm, stats in local_order.items()},
                owner_coverage=transfer.ratio(depth[CONTROL]["owners"], visible), scalar_constraints=scalar_summary)


@torch.inference_mode()
def run(args):
    torch.set_num_threads(1)
    start = perf_counter()
    check_hash(args.snapshot, SNAPSHOT_SHA256)
    check_hash(args.pose_receipt, POSE_RECEIPT_SHA256)
    prior = transfer.read(args.pose_receipt)
    cache_receipt = args.cache / "receipt.json"
    check_hash(cache_receipt, prior["provenance"]["cache_receipt"])
    field_receipt = transfer.read(cache_receipt)
    transfer.require_cache_provenance(field_receipt, args.snapshot)
    fixture = args.fixture_root / "frames" / transfer.DATASET
    entries, release = transfer.read_snapshot(fixture, args.snapshot)
    fields = transfer.unique_rows(field_receipt["frames"])
    archived = transfer.unique_rows(prior["frames"])
    if fields.keys() != archived.keys() or fields.keys() != {entry["id"] for entry in entries}:
        raise ValueError("Inputs must exactly cover the frozen pose-only panel")
    run_dir = args.camera_run
    check_hash(run_dir / "baseline.pt", BASELINE_SHA256)
    check_hash(run_dir / "camera.pt", CAMERA_SHA256)
    fit, _, _ = read_frozen_calibration(run_dir / "calibrated-depth.json")
    slope = fit["global_affine"][0]
    weights = torch.load(run_dir / "baseline.pt", map_location="cpu", weights_only=True)
    model = NativeReader(len(weights["materials"])).eval()
    model.load_state_dict(weights["weights"])
    reader, saved = load_reader(run_dir / "camera.pt")
    common_checkpoint_settings(weights, saved, TRAIN_SHA256)
    intrinsic = np.asarray(saved["intrinsic"])
    rays = patch_rays(saved["size"], intrinsic)
    vocabulary = set(saved["materials"])
    rows = []
    for entry in entries:
        name = entry["id"]
        image, normals, raw = transfer.load_source(fixture, args.cache, entry, fields[name])
        ids, confidence, _, learned_depth, valid, ray, rgb = predicted_fields(image, model, reader, saved, rays)
        affine = substitute_depth(raw, learned_depth, valid, fit)[0]["v1_global_affine"]
        wide, choice = choose_wide_rotation(rgb, normals, valid)

        def decode(depth):
            centers = invert(ray, depth, wide)
            if not np.array_equal(valid, (ids > 0) & np.isfinite(confidence) & np.isfinite(centers).all(-1)):
                raise ValueError(f"A scalar depth arm changed common V2 foreground on {name}")
            build = build_from_centers(centers, ids, confidence, saved["materials"])
            return build, winner_support(build, centers, ids, confidence)

        control, counts = decode(affine)
        if choice != archived[name]["wide_pose"] or fingerprint(control) != archived[name]["build_sha256"][CONTROL]:
            raise ValueError(f"Wide-pose source baseline did not replay exactly: {name}")

        # The source baseline is complete. Truth now selects one scalar per diagnostic arm only.
        folder = fixture / name
        owners, visible, truth, _, _ = transfer.load_reference(folder, entry, release[name], intrinsic)
        camera = transfer.read(folder / "labels.json")["camera"]
        expected, groups = reference_groups(owners, visible, camera, valid)
        near_left, near_right = nearby_depth_pairs(expected)
        estimates = scalar_maps(affine, raw, valid, slope, expected, groups)
        depths = {CONTROL: affine, **{arm: value for arm, (value, _) in estimates.items()}}
        builds, support = {CONTROL: control}, {CONTROL: counts}
        for arm in ORACLES:
            builds[arm], support[arm] = decode(depths[arm])
        budget, filtered, _ = budget_filters(builds, support)
        scores, points = {mode: {} for mode in MODES}, {mode: {} for mode in MODES}
        original = archived[name]["scores"]["ordinary"][CONTROL]
        owner_depth, depth_bands, order = {}, {}, {}
        for arm, build in builds.items():
            ordinary = (fixed_score(entry, build, owners, visible, truth, original["registration"]) if arm == CONTROL
                        else score_build(entry, build, owners, visible))
            shift = ordinary["registration"]
            limited = filtered[arm]["equal_output_count"]
            capped = fixed_score(entry, limited, owners, visible, truth, shift)
            for mode, variant, row in (("ordinary", build, ordinary), ("equal_output_count", limited, capped)):
                points[mode][arm] = located_sets(variant, owners, visible, truth, shift)
                scores[mode][arm] = transfer.covered_counts(row, points[mode][arm], truth, vocabulary)
            predicted = medians(depths[arm], groups)
            error = predicted - expected
            owner_depth[arm] = depth_errors(error)
            depth_bands[arm] = {band: depth_errors(error[(expected > lower) & (expected <= upper)])
                                for band, lower, upper in DEPTH_BANDS}
            gaps = predicted[near_right] - predicted[near_left]
            order[arm] = dict(pairs=len(gaps), correct=int((gaps > 0).sum()), tied=int((gaps == 0).sum()))
        if scores["ordinary"][CONTROL] != original:
            raise ValueError(f"Archived wide-affine ordinary score did not replay: {name}")
        comparisons = {mode: {arm: preservation(points[mode][CONTROL], points[mode][arm]) for arm in ORACLES}
                       for mode in MODES}
        rows.append(dict(id=name, family=entry["family"], split=entry["split"], visible_blocks=len(truth),
                         valid_foreground_patches=int(valid.sum()), labeled_valid_patches=sum(map(len, groups)),
                         field_sha256=fields[name]["field_sha256"], source_control_matched=True,
                         wide_affine_build_sha256=fingerprint(control), equal_output_count=budget,
                         scalars={arm: metadata for arm, (_, metadata) in estimates.items()}, scores=scores,
                         owner_depth=owner_depth, owner_depth_by_range=depth_bands,
                         nearby_owner_depth_order=order, paired=comparisons))
        print(f"{name}: source control verified and two reference scalars scored", flush=True)
    return dict(
        scope="Reference-assisted headroom for one global depth correction per frame on the frozen nonsealed panel.",
        nearby_order_rule="A pair consists of two distinct photographed owners in the same image with a reference "
                          "forward depth gap from 0.5 to 1.0 block inclusive. This does not require image adjacency.",
        scalar_rule="Fit the inverse intercept as median over photographed owners of 1/true_z minus frozen slope "
                    "times median raw inverse depth. Fit the positive multiplier as median true_z divided by median "
                    "original affine z. Use exactly the same true owner groups, with common valid source foreground.",
        geometry="Keep the same wide source pose, V4 center rays, V2 foreground and material, and decoder. Each "
                 "oracle changes only one scalar globally, even on unlabeled source foreground. Apply the positivity "
                 "constraint and clamp corrected depth to 4–128 blocks. The source control is unchanged.",
        scoring="One ordinary position-only translation per arm, plus the least output count over all three arms "
                 "at their original unfiltered translations. Equal-output count includes reference-assisted builds.",
        calibration_sha256=CALIBRATION_SHA256, pose_receipt_sha256=POSE_RECEIPT_SHA256, snapshot_sha256=SNAPSHOT_SHA256,
        cache_receipt_sha256=digest(cache_receipt), evaluator_sha256=digest(Path(__file__)),
        clip_depth_blocks=RULER_CLIP_BLOCKS, positive_inverse_guard=MIN_POSITIVE_RULER_INVERSE_DEPTH,
        frames=rows, results=dict(all_nonsealed=transfer.breakouts(rows, report_group), **{
            split: transfer.breakouts([row for row in rows if row["split"] == split], report_group)
            for split in transfer.FAMILIES_BY_SPLIT}),
        elapsed_seconds=perf_counter() - start, device="cpu", torch=str(torch.__version__), numpy=np.__version__,
    )


def self_test():
    affine = np.array([[10., 20., 40., 150.]])
    raw = np.array([[-.01, .005, .01, .3]])
    valid = np.array([[True, True, True, False]])
    adjusted, audit = predict_intercept(affine, raw, valid, 1., -.02)
    np.testing.assert_allclose(adjusted, [[128., 1 / (.015 + 1e-6), 1 / (.02 + 1e-6), 150.]])
    assert audit["positivity_bound_applied"] and audit["clipped_far_patches"] == 1
    scaled, audit = predict_multiplier(affine, valid, 4.)
    np.testing.assert_array_equal(scaled, [[40., 80., 128., 150.]])
    assert not audit["positivity_bound_applied"] and audit["clipped_far_patches"] == 1
    fitted = scalar_maps(affine, np.full_like(affine, 1 / 60), valid, 1., np.array([40., 80.]),
                         (np.array([0]), np.array([1])))
    assert fitted["reference_multiplier"][1]["applied_scalar"] == 4
    np.testing.assert_allclose(fitted["reference_intercept"][1]["fitted_scalar"], .01875 - 1/60)


def main():
    if sys.argv[1:] == ["--self-test"]:
        self_test()
        print("Reference scalar fitting, positivity constraint and common depth clipping passed")
        return
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("fixture-root", "snapshot", "cache", "pose-receipt", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--camera-run", type=Path, default=Path("runs/camera-pilot"))
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Use a fresh private diagnostic output path")
    result = run(args)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
