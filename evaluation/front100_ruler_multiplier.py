"""Compare a source texture multiplier against the same frozen ruler's inverse intercept."""

import argparse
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
from evaluation.calibrated_depth_support import read_frozen_calibration
from evaluation.camera_relative_pilot import TRAIN_SHA256, common_checkpoint_settings
from evaluation.depth_prior_pilot import budget_filters, fixed_score
from evaluation.front100_camera_ruler import (
    MIN_POSITIVE_RULER_INVERSE_DEPTH, MODES, RULER_CLIP_BLOCKS, SNAPSHOT_SHA256, chart_receipt,
    read_chart, report_panel, ruler_depth,
)
from evaluation.material_swap import fingerprint
from evaluation.pretrained_lattice_phase import located_sets, preservation
from evaluation.pretrained_normal_audit import OFFSET, STRIDE
from evaluation.texture_metric_scale import estimate_metric_scale
from evaluation.v1_hybrid_pilot import winner_support
from evaluation.wide_normal_pose import choose_wide_rotation
from training.dataset import digest
from unrenderer.camera_relative import build_from_centers, load_reader, patch_rays
from unrenderer.native import NativeReader


FACTORIAL_SHA256 = "ed75843e5b18bd250bf9e09a1abdf969e7b3a81d8a7d7402a04c37ead6d44cf2"
AFFINE = "wide_affine"
INTERCEPT = "wide_ruler"
MULTIPLIER = "wide_multiplier"
CONTROLS = (AFFINE, INTERCEPT)
ARMS = (*CONTROLS, MULTIPLIER)
PAIRINGS = {"intercept_vs_affine": CONTROLS, "multiplier_vs_affine": (AFFINE, MULTIPLIER),
            "multiplier_vs_intercept": (INTERCEPT, MULTIPLIER)}


def metric_multiplier(affine, valid, slope, baseline_intercept, baseline_clip, ruler):
    if not ruler["applied"]:
        return affine, dict(multiplier=1., chart_medians={}, clipped_near_patches=0, clipped_far_patches=0)
    charts = {name: [] for name in ruler["eligible_chart_ids"]}
    near, far = baseline_clip
    for anchor in ruler["anchors"]:
        affine_inverse = float(np.clip(slope * anchor["raw_inverse"] + baseline_intercept, 1 / far, 1 / near))
        charts[anchor["chart_id"]].append(anchor["chart_depth_blocks"] * affine_inverse)
    if not charts or any(not ratios for ratios in charts.values()):
        raise ValueError("The accepted ruler must supply the same witnesses for every selected chart")
    chart_medians = {chart: float(np.median(ratios)) for chart, ratios in charts.items()}
    multiplier = float(np.median(list(chart_medians.values())))
    if not np.isfinite(multiplier) or multiplier <= 0:
        raise ValueError("The unchanged ruler gate admitted a nonpositive multiplier")
    scaled = affine[valid] * multiplier
    if not (np.isfinite(scaled) & (scaled > 0)).all() or not (1 / scaled > MIN_POSITIVE_RULER_INVERSE_DEPTH).all():
        raise ValueError("The unchanged ruler gate admitted depths outside the positive safety constraint")
    near, far = RULER_CLIP_BLOCKS
    depth = affine.copy()
    depth[valid] = np.clip(scaled, near, far)
    return depth, dict(multiplier=multiplier, chart_medians=chart_medians,
                       clipped_near_patches=int((scaled < near).sum()), clipped_far_patches=int((scaled > far).sum()))


def paired_scores(entry, builds, capped, owners, visible, truth, materials, archive):
    scores, points = {mode: {} for mode in MODES}, {mode: {} for mode in MODES}
    for arm, build in builds.items():
        if arm in CONTROLS or builds[AFFINE] == build:
            control = arm if arm in CONTROLS else AFFINE
            prior = archive[control]
            ordinary = fixed_score(entry, build, owners, visible, truth, prior["registration"])
        else:
            ordinary = score_build(entry, build, owners, visible)
        shift = ordinary["registration"]
        common = fixed_score(entry, capped[arm], owners, visible, truth, shift)
        for mode, variant, row in (("ordinary", build, ordinary), ("equal_output_count", capped[arm], common)):
            locations = located_sets(variant, owners, visible, truth, shift)
            points[mode][arm] = locations
            scores[mode][arm] = transfer.covered_counts(row, locations, truth, materials)
        if arm in CONTROLS and scores["ordinary"][arm] != archive[arm]:
            raise ValueError(f"Archived ordinary control did not replay: {entry['id']}/{arm}")
    paired = {mode: {label: preservation(positions[old], positions[new]) for label, (old, new) in PAIRINGS.items()}
              for mode, positions in points.items()}
    return scores, paired


def measure_depth(depths, owners, visible, label, valid, witnesses):
    expected, groups = reference_groups(owners, visible, label, valid)
    sampled = owners[OFFSET::STRIDE, OFFSET::STRIDE].ravel()
    witness_owners = set()
    for witness in witnesses:
        x, y = np.floor(witness["pixel_xy"]).astype(int)
        if 0 <= y < owners.shape[0] and 0 <= x < owners.shape[1]:
            photographed = visible.get(int(owners[y, x]))
            if photographed is not None:
                witness_owners.add(photographed["id"])
    nonanchor = np.asarray([visible[int(sampled[indices[0]])]["id"] not in witness_owners for indices in groups])
    all_supported, without_witness = {}, {}
    for arm, depth in depths.items():
        errors = medians(depth, groups) - expected
        all_supported[arm] = depth_stats(errors)
        without_witness[arm] = depth_stats(errors[nonanchor])
    return all_supported, without_witness, len(witness_owners)


def depth_stats(errors):
    absolute = float(np.abs(errors).sum())
    return dict(owners=len(errors), absolute_error_sum=absolute,
                mean_absolute_error_blocks=transfer.ratio(absolute, len(errors)),
                mean_signed_error_blocks=transfer.ratio(float(errors.sum()), len(errors)),
                near_half_block=int((np.abs(errors) <= .5).sum()))


def report(rows):
    panel_rows = [
        dict(row, owner_depth={"affine": row["owner_depth"][AFFINE], **row["owner_depth"]})
        for row in rows
    ]
    scores = report_panel(panel_rows)
    del scores["owner_depth"]["affine"]
    nonanchor = {}
    for arm in ARMS:
        count = sum(row["nonanchor_owner_depth"][arm]["owners"] for row in rows)
        absolute = sum(row["nonanchor_owner_depth"][arm]["absolute_error_sum"] for row in rows)
        half = sum(row["nonanchor_owner_depth"][arm]["near_half_block"] for row in rows)
        nonanchor[arm] = dict(owners=count, mean_absolute_error_blocks=transfer.ratio(absolute, count), near_half_block=half)
    return dict(**scores, nonanchor_owner_depth=nonanchor,
                witness_pixel_owners_excluded=sum(row["witness_pixel_owners"] for row in rows))


@torch.inference_mode()
def run(args):
    start = perf_counter()
    torch.set_num_threads(1)
    check_hash(args.snapshot, SNAPSHOT_SHA256)
    check_hash(args.factorial_receipt, FACTORIAL_SHA256)
    archive = transfer.read(args.factorial_receipt)
    provenance = archive["provenance"]
    check_hash(args.cache / "receipt.json", provenance["cache_receipt"])
    check_hash(args.charts / "receipt.json", provenance["chart_receipt"])
    check_hash(Path(estimate_metric_scale.__code__.co_filename), provenance["ruler_code"])
    fixture = args.fixture_root / "frames" / transfer.DATASET
    entries, release = transfer.read_snapshot(fixture, args.snapshot)
    cached = transfer.read(args.cache / "receipt.json")
    transfer.require_cache_provenance(cached, args.snapshot)
    fields = transfer.unique_rows(cached["frames"])
    prior = transfer.unique_rows(archive["frames"])
    charts = chart_receipt(args.charts, entries)
    if fields.keys() != prior.keys() or prior.keys() != {entry["id"] for entry in entries}:
        raise ValueError("All inputs must match the predeclared nonsealed panel")
    if sum(row["ruler"]["applied"] for row in prior.values()) != 8:
        raise ValueError("The exact frozen gate accepted eight source frames")
    run_dir = args.camera_run
    check_hash(run_dir / "baseline.pt", BASELINE_SHA256)
    check_hash(run_dir / "camera.pt", CAMERA_SHA256)
    fit, _, _ = read_frozen_calibration(run_dir / "calibrated-depth.json")
    slope, intercept = fit["global_affine"]
    weights = torch.load(run_dir / "baseline.pt", map_location="cpu", weights_only=True)
    baseline = NativeReader(len(weights["materials"])).eval()
    baseline.load_state_dict(weights["weights"])
    model, saved = load_reader(run_dir / "camera.pt")
    common_checkpoint_settings(weights, saved, TRAIN_SHA256)
    intrinsic = np.asarray(saved["intrinsic"])
    rays = patch_rays(saved["size"], intrinsic)
    materials = set(saved["materials"])
    rows = []
    for entry in entries:
        name = entry["id"]
        previous = prior[name]
        image, normal, raw = transfer.load_source(fixture, args.cache, entry, fields[name])
        ids, confidence, _, learned, valid, ray, rgb = predicted_fields(image, baseline, model, saved, rays)
        base_depth = substitute_depth(raw, learned, valid, fit)[0]["v1_global_affine"]
        wide, choice = choose_wide_rotation(rgb, normal, valid)
        packet = read_chart(args.charts, entry, charts)
        gate = estimate_metric_scale(packet, raw.astype(np.float32), intrinsic, slope, intercept, valid=valid)
        if gate != previous["ruler"] or choice != previous["wide_pose"]:
            raise ValueError(f"Frozen ruler witnesses, acceptance gate or wide pose did not replay: {name}")
        changed, multiplier = metric_multiplier(base_depth, valid, slope, intercept, fit["clip_depth_blocks"], gate)
        depths = {AFFINE: base_depth, INTERCEPT: ruler_depth(base_depth, raw, valid, slope, gate), MULTIPLIER: changed}
        builds, support = {}, {}
        for arm, depth in depths.items():
            centers = invert(ray, depth, wide)
            if not np.array_equal(valid, (ids > 0) & np.isfinite(confidence) & np.isfinite(centers).all(-1)):
                raise ValueError(f"A depth arm changed the frozen V2 foreground: {name}")
            build = build_from_centers(centers, ids, confidence, saved["materials"])
            builds[arm] = build
            support[arm] = winner_support(build, centers, ids, confidence)
        if not gate["applied"] and any(build != builds[AFFINE] for build in builds.values()):
            raise ValueError(f"Ruler abstention failed exact unchanged decoder replay: {name}")
        hashes = {arm: fingerprint(build) for arm, build in builds.items()}
        if any(hashes[arm] != previous["build_sha256"][arm] for arm in CONTROLS):
            raise ValueError(f"Matched source controls did not replay: {name}")
        budget, filtered, _ = budget_filters(builds, support)
        capped = {arm: filtered[arm]["equal_output_count"] for arm in ARMS}

        # All chart signals, adjustments, relative builds and the source output budget are frozen here.
        folder = fixture / name
        owners, visible, truth, _, _ = transfer.load_reference(folder, entry, release[name], intrinsic)
        camera = transfer.read(folder / "labels.json")["camera"]
        scores, paired = paired_scores(entry, builds, capped, owners, visible, truth, materials,
                                       previous["scores"]["ordinary"])
        depth_metrics, nonanchor, affected = measure_depth(depths, owners, visible, camera, valid, gate["anchors"]
                                                           if gate["applied"] else [])
        rows.append(dict(id=name, family=entry["family"], split=entry["split"], visible_blocks=len(truth),
                         camera=previous["camera"], wide_pose=choice, ruler=dict(applied=gate["applied"], reason=gate["reason"],
                                                                                anchor_count=gate["anchor_count"]),
                         multiplier=multiplier, witness_pixel_owners=affected, build_sha256=hashes,
                         common_output_count=budget, scores=scores, paired=paired, owner_depth=depth_metrics,
                         nonanchor_owner_depth=nonanchor))
        print(f"{name}: frozen controls replayed; accepted multiplier={gate['applied']}", flush=True)
    populations = dict(all_nonsealed=rows, accepted=[row for row in rows if row["ruler"]["applied"]],
                       abstained=[row for row in rows if not row["ruler"]["applied"]])
    return dict(
        scope="Exploratory source-only formula comparison on an already-scored panel, with fixed source gates.",
        recipe="For each originally accepted surface representative chart, take median witness ratio of chart "
               "metric center depth to unchanged affine depth at that witness. Take the median across those charts. "
               "Scale the original affine field once and keep the original accepted ruler guard and frozen wide pose. "
               "Physical clipping can introduce depth ties but cannot reverse depth order.",
        scoring="Ordinary registration is one position-only translation per full build. The three-way equal-output "
                "budget retains each arm's original unfiltered translation. Non-anchor depth excludes any photographed "
                "owner sampled at a witness's source-pixel center, using reference labels for scoring only.",
        pinned_factorial_sha256=FACTORIAL_SHA256, evaluator_sha256=digest(Path(__file__)), provenance=provenance,
        results={label: transfer.breakouts(group, report) for label, group in populations.items()}, frames=rows,
        elapsed_seconds=perf_counter() - start, device="cpu", torch=str(torch.__version__),
    )


def self_test():
    affine = np.array([[10., 20., 30., 90.]])
    valid = np.array([[True, True, True, False]])
    assert metric_multiplier(affine, valid, 1, 0, (10, 30), dict(applied=False))[0] is affine
    gate = dict(applied=True, eligible_chart_ids=["a", "b"], anchors=[
        dict(chart_id="a", raw_inverse=.1, chart_depth_blocks=20),
        dict(chart_id="a", raw_inverse=.1, chart_depth_blocks=40),
        dict(chart_id="a", raw_inverse=.1, chart_depth_blocks=60),
        dict(chart_id="b", raw_inverse=.05, chart_depth_blocks=80),
    ])
    scaled, info = metric_multiplier(affine, valid, 1, 0, (10, 30), gate)
    assert info["chart_medians"] == {"a": 4., "b": 4.} and info["multiplier"] == 4
    np.testing.assert_array_equal(scaled, [[40, 80, 120, 90]])
    gate["anchors"][-1]["chart_depth_blocks"] = 120
    scaled, info = metric_multiplier(affine, valid, 1, 0, (10, 30), gate)
    assert info["multiplier"] == 5 and info["clipped_far_patches"] == 1
    np.testing.assert_array_equal(scaled, [[50, 100, 128, 90]])


def main():
    if sys.argv[1:] == ["--self-test"]:
        self_test()
        print("Frozen abstention, equally weighted chart medians and rank-preserving range guard passed")
        return
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("fixture-root", "snapshot", "cache", "charts", "factorial-receipt", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--camera-run", type=Path, default=Path("runs/camera-pilot"))
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Use a fresh private result path")
    results = run(args)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(results, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
