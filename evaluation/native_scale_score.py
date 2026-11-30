"""Evaluate the frozen chart multiplier, inverse intercept and affine depth on native views."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from evaluation.calibrated_depth_pilot import invert, predicted_fields, read_camera, reference_groups, score_build, substitute_depth
from evaluation.depth_prior_pilot import budget_filters, fixed_score, report_placement
from evaluation.front100_camera_ruler import ruler_depth
from evaluation.front100_ruler_multiplier import AFFINE, ARMS, INTERCEPT, MULTIPLIER, PAIRINGS, measure_depth, metric_multiplier
from evaluation.image_depth_calibration import load_frozen
from evaluation.material_swap import fingerprint
from evaluation.native_scale_panel import (
    ARCHIVED_BUILDER_SHA256, ATLAS_SHA256, DATASET, LEGACY_REVISION, MODELS, NONSEALED, PLAN_SHA256, check,
)
from evaluation.pretrained_lattice_phase import located_sets, preservation
from evaluation.texture_metric_scale import chart_convention, estimate_metric_scale, read
from evaluation.v1_hybrid_pilot import winner_support
from evaluation.wide_normal_pose import choose_wide_rotation
from training.dataset import digest, frame
from unrenderer.camera_relative import build_from_centers


MODES = ("ordinary", "equal_output_count", "affine_shift", "equal_output_affine_shift")
SNAPSHOT_SHA256 = "65ccd49fef29cfcb4c540f7e91e3febda6fa3ac25673e5bbce12bf1e4fd113b0"


def stage(root, entry, cache, cached, frozen):
    model, reader, saved, rays, calibration = frozen
    name = entry["id"]
    rgb = root / "frames" / name / "rgb.png"
    check(rgb, entry["files"]["rgb.png"])
    if cached["rgb_sha256"] != entry["files"]["rgb.png"]:
        raise ValueError(f"Cache RGB differs on {name}")
    field = cache / f"{name}.npz"
    check(field, cached["field_sha256"])
    with np.load(field, allow_pickle=False) as data:
        normals = data["normal"]
        raw = data["depth"].astype(np.float64)
    chart = cache / name / "charts.json"
    check(chart, cached["charts_sha256"])
    packet = read(chart)
    chart_convention(packet, cached["rgb_sha256"])

    ids, confidence, _, learned, valid, ray, rotation = predicted_fields(rgb, model, reader, saved, rays)
    affine = substitute_depth(raw, learned, valid, calibration)[0]["v1_global_affine"]
    slope, intercept = calibration["global_affine"]
    wide, camera_choice = choose_wide_rotation(rotation, normals, valid)
    result = estimate_metric_scale(packet, raw.astype(np.float32), np.asarray(saved["intrinsic"]),
                                   slope, intercept, valid=valid)
    intercept_depth = ruler_depth(affine, raw, valid, slope, result)
    multiplier_depth, multiplier = metric_multiplier(
        affine, valid, slope, intercept, calibration["clip_depth_blocks"], result)
    depths = {AFFINE: affine, INTERCEPT: intercept_depth, MULTIPLIER: multiplier_depth}
    builds, support = {}, {}
    for arm, depth in depths.items():
        centers = invert(ray, depth, wide)
        if not np.array_equal(valid, (ids > 0) & np.isfinite(confidence) & np.isfinite(centers).all(-1)):
            raise ValueError(f"{arm} changed the frozen foreground on {name}")
        build = build_from_centers(centers, ids, confidence, saved["materials"])
        builds[arm] = build
        support[arm] = winner_support(build, centers, ids, confidence)
    if not result["applied"] and any(builds[arm] != builds[AFFINE] for arm in (INTERCEPT, MULTIPLIER)):
        raise ValueError(f"Ruler abstention did not replay affine exactly on {name}")
    budget, filtered, _ = budget_filters(builds, support)
    capped = {arm: filtered[arm]["equal_output_count"] for arm in builds}
    return dict(entry=entry, rgb=rgb, valid=valid, depths=depths, builds=builds, capped=capped,
                ruler=result, multiplier=multiplier, camera_choice=camera_choice, budget=budget,
                build_hashes={arm: fingerprint(build) for arm, build in builds.items()},
                chart_sha256=cached["charts_sha256"], field_sha256=cached["field_sha256"])


def score_case(root, case, saved, affine_far):
    entry = case["entry"]
    _, owners, visible = frame(root, entry, entry["split"])
    label = read_camera(case["rgb"])
    if not np.allclose(label["K"], saved["intrinsic"], atol=.005, rtol=0):
        raise ValueError(f"Camera reference and frozen native intrinsics differ on {entry['id']}")
    truth = {tuple(block["xyz_world"]): block["block_id"] for block in visible.values()}
    if len(truth) != entry["visible_blocks"]:
        raise ValueError(f"Visible truth differs from the audited frame: {entry['id']}")
    builds, capped = case["builds"], case["capped"]
    scores = {mode: {} for mode in MODES}
    locations = {mode: {} for mode in MODES}
    shifts = {}
    for arm in ARMS:
        duplicate = next((old for old in shifts if builds[arm] == builds[old] and capped[arm] == capped[old]), None)
        if duplicate is not None:
            shifts[arm] = shifts[duplicate]
            for mode in MODES:
                scores[mode][arm] = scores[mode][duplicate]
                locations[mode][arm] = locations[mode][duplicate]
            continue
        row = score_build(entry, builds[arm], owners, visible)
        shifts[arm] = row["registration"]
        affine_shift = shifts[AFFINE]
        for mode, build, translation in (
                ("ordinary", builds[arm], shifts[arm]), ("equal_output_count", capped[arm], shifts[arm]),
                ("affine_shift", builds[arm], affine_shift),
                ("equal_output_affine_shift", capped[arm], affine_shift)):
            scores[mode][arm] = row if mode == "ordinary" else fixed_score(entry, build, owners, visible, truth, translation)
            locations[mode][arm] = located_sets(build, owners, visible, truth, translation)
    paired = {mode: {name: preservation(positions[old], positions[new]) for name, (old, new) in PAIRINGS.items()}
              for mode, positions in locations.items()}
    ruler = case["ruler"]
    depth, nonwitness, witness_count = measure_depth(
        case["depths"], owners, visible, label, case["valid"], ruler["anchors"] if ruler["applied"] else [])
    expected, _ = reference_groups(owners, visible, label, case["valid"])
    print(f"Scored {entry['id']}: {ruler['reason']}", flush=True)
    return dict(**entry, expected_owner_depth=dict(owners=len(expected), minimum_blocks=float(expected.min()),
                    median_blocks=float(np.median(expected)), maximum_blocks=float(expected.max()),
                    above_affine_far=int((expected > affine_far).sum())),
                owner_depth=depth, nonwitness_owner_depth=nonwitness, ruler_witness_owners=witness_count,
                equal_output_count=case["budget"], ruler=ruler, multiplier=case["multiplier"],
                wide_pose=case["camera_choice"], chart_sha256=case["chart_sha256"], field_sha256=case["field_sha256"],
                build_sha256=case["build_hashes"], scores=scores, paired=paired)


def rollup(rows):
    def depths(name):
        result = {}
        for arm in ARMS:
            stats = [row[name][arm] for row in rows]
            owners = sum(r["owners"] for r in stats)
            result[arm] = dict(owners=owners,
                               mean_absolute_error_blocks=sum(r["absolute_error_sum"] for r in stats) / owners
                               if owners else None, within_half=sum(r["near_half_block"] for r in stats))
        return result

    if not rows:
        return dict(frames=0)
    scored = {mode: {arm: report_placement([row["scores"][mode][arm] for row in rows])
                     for arm in ARMS} for mode in MODES}
    paired = {}
    for mode in MODES:
        counts = defaultdict(lambda: defaultdict(Counter))
        for row in rows:
            for name, values in row["paired"][mode].items():
                for target, changes in values.items():
                    counts[name][target].update(changes)
        paired[mode] = counts
    return dict(frames=len(rows), families=len({row["family"] for row in rows}),
                ruler_applied=sum(row["ruler"]["applied"] for row in rows),
                ruler_reasons=Counter(row["ruler"]["reason"] for row in rows),
                common_outputs=sum(row["equal_output_count"] for row in rows),
                visible_owners=sum(row["visible_blocks"] for row in rows),
                owner_depth=depths("owner_depth"), nonwitness_owner_depth=depths("nonwitness_owner_depth"),
                scores=scored, paired=paired)


@torch.inference_mode()
def run(args):
    start = perf_counter()
    torch.set_num_threads(1)
    check(args.snapshot, SNAPSHOT_SHA256)
    snapshot = read(args.snapshot)
    receipt_path = args.cache / "receipt.json"
    receipt = read(receipt_path)
    facts = (receipt["snapshot_sha256"], receipt["complete"], receipt["legacy_revision"], receipt["atlas_sha256"],
             receipt["archived_builder_sha256"], receipt["model_sha256"])
    if facts != (SNAPSHOT_SHA256, True, LEGACY_REVISION, ATLAS_SHA256, ARCHIVED_BUILDER_SHA256,
                 {key: value[1] for key, value in MODELS.items()}):
        raise ValueError("Chart receipt must use the exact native panel and frozen configuration")
    cached = {row["id"]: row for row in receipt["frames"]}
    entries = snapshot["frames"]
    if len(cached) != len(entries) or cached.keys() != {row["id"] for row in entries}:
        raise ValueError("Chart cache does not cover the frozen native panel")
    if (snapshot["dataset"], snapshot["plan_sha256"]) != (DATASET, PLAN_SHA256):
        raise ValueError("Unexpected native panel provenance")
    for row in entries:
        if row["split"] not in NONSEALED or Path(row["id"]).name != row["id"]:
            raise ValueError("Only nonsealed native views are eligible")
    model, reader, saved, rays, calibration, _, _ = load_frozen(args.camera_run)
    frozen = model, reader, saved, rays, calibration

    cases = [stage(args.root, entry, args.cache, cached[entry["id"]], frozen) for entry in entries]
    source_seconds = perf_counter() - start
    print(f"Frozen {len(cases)} source build sets before opening scoring labels", flush=True)
    rows = [score_case(args.root, case, saved, calibration["clip_depth_blocks"][1]) for case in cases]
    buckets = dict(all=rows,
                   near=[row for row in rows if row["distance_slice"] == "near"],
                   relative_far=[row for row in rows if row["distance_slice"] == "relative_far"],
                   accepted=[row for row in rows if row["ruler"]["applied"]],
                   abstained=[row for row in rows if not row["ruler"]["applied"]])
    result = dict(
        scope="Within-dataset withheld layouts on 12 family IDs already evaluated in the camera-relative "
              "development panels and absent from the frozen camera fit. Both distance slices stay within the "
              "native layout-midpoint operating range.",
        artifacts_sha256=dict(snapshot=SNAPSHOT_SHA256, cache=digest(receipt_path),
                              frozen_camera=digest(args.camera_run / "camera.pt"),
                              frozen_affine=digest(args.camera_run / "calibrated-depth.json")),
        code_sha256={name: digest(Path(function.__code__.co_filename)) for name, function in (
            ("scoring", score_case), ("scale_formula", metric_multiplier), ("chart_gate", estimate_metric_scale),
            ("wide_pose", choose_wide_rotation), ("intercept_formula", ruler_depth))},
        archive_chart_seconds=receipt["elapsed_seconds"], source_seconds=source_seconds,
        total_score_seconds=perf_counter() - start, device="cpu", torch=str(torch.__version__),
        frames=rows, groups={name: rollup(bucket) for name, bucket in buckets.items()},
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2, allow_nan=False)
        handle.write("\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "snapshot", "cache", "camera-run", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Use a fresh score receipt path")
    run(args)


if __name__ == "__main__":
    main()
