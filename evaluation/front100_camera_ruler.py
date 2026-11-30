"""Compare frozen normal-pose banks and a source-only texture metric ruler on Front 100."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import partial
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
from evaluation.material_swap import fingerprint
from evaluation.pretrained_lattice_phase import located_sets, preservation
from evaluation.pretrained_normal_pose import choose_rotation
from evaluation.v1_hybrid_pilot import winner_support
from evaluation.wide_normal_pose import WIDE_ABSOLUTE_PITCHES, WIDE_YAW_OFFSETS, choose_wide_rotation
from training.dataset import digest
from unrenderer.camera_relative import build_from_centers, load_reader, patch_rays
from unrenderer.native import NativeReader


SNAPSHOT_SHA256 = "83b91b130c77d0d22c34562108e367ef18fcf807d81ad8442a9836235251149a"
RULER_CLIP_BLOCKS = (4, 128)
MIN_POSITIVE_RULER_INVERSE_DEPTH = 1e-6
POSE_ARMS = ("legacy_affine", "wide_affine")
RULER_ARMS = ("legacy_ruler", "wide_ruler")
CONTRASTS = dict(pose_at_affine=POSE_ARMS, pose_at_ruler=RULER_ARMS,
                 ruler_at_legacy=(POSE_ARMS[0], RULER_ARMS[0]), ruler_at_wide=(POSE_ARMS[1], RULER_ARMS[1]),
                 combined_vs_incumbent=(POSE_ARMS[0], RULER_ARMS[1]))
MODES = ("ordinary", "equal_output_count")


def chart_receipt(chart_dir, entries):
    data = transfer.read(chart_dir / "receipt.json")
    rows = transfer.unique_rows(data["frames"])
    if (data["snapshot_sha256"] != SNAPSHOT_SHA256 or data["legacy_revision"] != transfer.LEGACY_REVISION
            or not data["complete"] or rows.keys() != {entry["id"] for entry in entries}):
        raise ValueError("Chart archive must cover the exact frozen nonsealed panel")
    return rows


def read_chart(chart_dir, entry, charts):
    name = entry["id"]
    rgb_hash = entry["files"]["rgb.png"]
    prior = charts[name]
    path = chart_dir / name / "charts.json"
    check_hash(path, prior["charts_sha256"])
    packet = transfer.read(path)
    if prior["rgb_sha256"] != rgb_hash or packet["source_sha256"] != rgb_hash:
        raise ValueError(f"Chart packet uses a different RGB source: {name}")
    return packet


def ruler_depth(affine, raw_inverse, valid, slope, result):
    if not result["applied"]:
        return affine
    inverse = slope * raw_inverse[valid] + result["intercept"]
    if not (np.isfinite(inverse) & (inverse > MIN_POSITIVE_RULER_INVERSE_DEPTH)).all():
        raise ValueError("An accepted ruler must stay safely positive on all valid source patches")
    near, far = RULER_CLIP_BLOCKS
    adjusted = affine.copy()
    adjusted[valid] = 1 / np.clip(inverse, 1 / far, 1 / near)
    return adjusted


def make_builds(depths, legacy, wide, ray, valid, ids, confidence, materials):
    specs = {"legacy_affine": ("affine", legacy), "wide_affine": ("affine", wide)}
    if "ruler" in depths:
        specs.update(legacy_ruler=("ruler", legacy), wide_ruler=("ruler", wide))
    builds, counts = {}, {}
    for name, (depth_name, orientation) in specs.items():
        centers = invert(ray, depths[depth_name], orientation)
        if not np.array_equal(valid, (ids > 0) & np.isfinite(confidence) & np.isfinite(centers).all(-1)):
            raise ValueError(f"{name} changed common V2 foreground support")
        build = build_from_centers(centers, ids, confidence, materials)
        builds[name] = build
        counts[name] = winner_support(build, centers, ids, confidence)
    if "ruler" in depths and np.array_equal(depths["affine"], depths["ruler"], equal_nan=True):
        if any(builds[original] != builds[changed] for original, changed in zip(POSE_ARMS, RULER_ARMS, strict=True)):
            raise ValueError("Unchanged ruler depth failed exact build replay")
    if np.array_equal(legacy, wide) and any(builds[a] != builds[b] for a, b in (POSE_ARMS, RULER_ARMS)
                                            if a in builds):
        raise ValueError("Unchanged pose failed exact build replay")
    budget, filtered, _ = budget_filters(builds, counts)
    capped = {arm: option["equal_output_count"] for arm, option in filtered.items()}
    return builds, capped, budget


def score_builds(entry, builds, capped, owners, visible, truth, vocabulary):
    scores = {mode: {} for mode in MODES}
    locations = {mode: {} for mode in MODES}
    for name, build in builds.items():
        # An abstained ruler can replay the exact affine build and support ranking.
        duplicate = next((arm for arm in scores["ordinary"]
                          if build == builds[arm] and capped[name] == capped[arm]), None)
        if duplicate is not None:
            for mode in MODES:
                scores[mode][name] = scores[mode][duplicate]
                locations[mode][name] = locations[mode][duplicate]
            continue
        ordinary = score_build(entry, build, owners, visible)
        translation = ordinary["registration"]
        common = fixed_score(entry, capped[name], owners, visible, truth, translation)
        for mode, output, row in (("ordinary", build, ordinary), ("equal_output_count", capped[name], common)):
            points = located_sets(output, owners, visible, truth, translation)
            scores[mode][name] = transfer.covered_counts(row, points, truth, vocabulary)
            locations[mode][name] = points
    pairs = {mode: {label: preservation(locations[mode][old], locations[mode][new])
                    for label, (old, new) in CONTRASTS.items() if old in builds and new in builds} for mode in MODES}
    return scores, pairs


def measure_owner_depth(depths, owners, visible, camera_label, valid):
    expected, groups = reference_groups(owners, visible, camera_label, valid)
    scores = {}
    for arm, values in depths.items():
        errors = medians(values, groups) - expected
        scores[arm] = dict(owners=len(errors), absolute_error_sum=float(np.abs(errors).sum()),
                           mean_absolute_error_blocks=float(np.abs(errors).mean()),
                           mean_signed_error_blocks=float(errors.mean()), near_half_block=int((np.abs(errors) <= .5).sum()))
    return scores


def report_panel(rows):
    scores = {mode: {arm: transfer.report_scores([row["scores"][mode][arm] for row in rows])
                     for arm in rows[0]["scores"][mode]} for mode in MODES}
    changes = {mode: defaultdict(lambda: defaultdict(Counter)) for mode in MODES}
    for row in rows:
        for mode, contrasts in row["paired"].items():
            for label, metrics in contrasts.items():
                for metric, counts in metrics.items():
                    changes[mode][label][metric].update(counts)
    depth_scores = {}
    for tag in rows[0]["owner_depth"]:
        depth = [row["owner_depth"][tag] for row in rows]
        owners = sum(row["owners"] for row in depth)
        absolute = sum(row["absolute_error_sum"] for row in depth)
        signed = sum(row["mean_signed_error_blocks"] * row["owners"] for row in depth)
        depth_scores[tag] = dict(owners=owners, mean_absolute_error_blocks=transfer.ratio(absolute, owners),
                                 mean_signed_error_blocks=transfer.ratio(signed, owners),
                                 near_half_block=sum(row["near_half_block"] for row in depth))
    camera = {}
    for tag in ("legacy", "wide"):
        values = {axis: np.asarray([row["camera"][tag][f"{axis}_error_degrees"] for row in rows])
                  for axis in ("angle", "yaw", "pitch")}
        camera[tag] = {axis: dict(mean=float(errors.mean()), median=float(np.median(errors)),
                                  mean_absolute=float(np.abs(errors).mean())) for axis, errors in values.items()}
    return dict(frames=len(rows), scores=scores, paired=changes, camera=camera, owner_depth=depth_scores,
                photographed_owner_depth_coverage=transfer.ratio(depth_scores["affine"]["owners"],
                                                                 sum(row["visible_blocks"] for row in rows)),
                ruler_applied_frames=sum(row["ruler"].get("applied", False) for row in rows),
                wide_bank_chosen_frames=sum(row["wide_pose"]["selected_bank"] == "wide" for row in rows))


def load_frame_scorer(args, fixture, charts):
    torch.set_num_threads(1)
    estimate = None
    if charts is not None:
        from evaluation.texture_metric_scale import estimate_metric_scale
        estimate = estimate_metric_scale
    run_dir = args.camera_run
    check_hash(run_dir / "baseline.pt", BASELINE_SHA256)
    check_hash(run_dir / "camera.pt", CAMERA_SHA256)
    fit, _, _ = read_frozen_calibration(run_dir / "calibrated-depth.json")
    weights = torch.load(run_dir / "baseline.pt", map_location="cpu", weights_only=True)
    baseline = NativeReader(len(weights["materials"])).eval()
    baseline.load_state_dict(weights["weights"])
    reader, saved = load_reader(run_dir / "camera.pt")
    common_checkpoint_settings(weights, saved, TRAIN_SHA256)
    intrinsic = np.asarray(saved["intrinsic"])
    rays = patch_rays(saved["size"], intrinsic)
    vocabulary = set(saved["materials"])
    return partial(score_frame, fixture=fixture, cache=args.cache, chart_dir=args.charts, charts=charts,
                   estimate=estimate, baseline=baseline, reader=reader, saved=saved, fit=fit,
                   intrinsic=intrinsic, rays=rays, vocabulary=vocabulary)


@torch.inference_mode()
def score_frame(work, *, fixture, cache, chart_dir, charts, estimate, baseline, reader, saved, fit, intrinsic,
                rays, vocabulary):
    started_frame = perf_counter()
    entry, field, release = work
    name = entry["id"]
    image, normals, raw = transfer.load_source(fixture, cache, entry, field)
    ids, confidence, _, depth, valid, ray, rgb = predicted_fields(image, baseline, reader, saved, rays)
    affine = substitute_depth(raw, depth, valid, fit)[0]["v1_global_affine"]
    legacy, original_pose = choose_rotation(rgb, normals, valid)
    wide, expanded_pose = choose_wide_rotation(rgb, normals, valid)
    depths = dict(affine=affine)
    audit = dict(reason="pose-only")
    if charts is not None:
        packet = read_chart(chart_dir, entry, charts)
        slope, intercept = fit["global_affine"]
        audit = estimate(packet, raw.astype(np.float32), intrinsic, slope, intercept, valid=valid)
        depths["ruler"] = ruler_depth(affine, raw, valid, slope, audit)
        if not audit["applied"] and not np.array_equal(depths["ruler"], affine, equal_nan=True):
            raise ValueError(f"Ruler abstention changed original depth on {name}")
    builds, capped, budget = make_builds(depths, legacy, wide, ray, valid, ids, confidence, saved["materials"])
    built = perf_counter()

    # All poses, depths, and relative builds are fixed before any labels are read.
    folder = fixture / name
    owners, visible, truth, target, _ = transfer.load_reference(folder, entry, release, intrinsic)
    camera_label = transfer.read(folder / "labels.json")["camera"]
    scores, pairs = score_builds(entry, builds, capped, owners, visible, truth, vocabulary)
    owner_depth = measure_owner_depth(depths, owners, visible, camera_label, valid)
    return dict(id=name, family=entry["family"], split=entry["split"], visible_blocks=len(truth),
                rgb_sha256=field["rgb_sha256"], field_sha256=field["field_sha256"],
                charts_sha256=charts[name]["charts_sha256"] if charts else None,
                legacy_pose=original_pose, wide_pose=expanded_pose, ruler=audit,
                camera=dict(legacy=transfer.camera_metrics(legacy, target), wide=transfer.camera_metrics(wide, target)),
                owner_depth=owner_depth, scores=scores, paired=pairs, common_output_count=budget,
                build_sha256={arm: fingerprint(build) for arm, build in builds.items()},
                source_seconds=built - started_frame, scoring_seconds=perf_counter() - built)


def initialize_worker(args, fixture, charts):
    global _worker_scorer
    _worker_scorer = load_frame_scorer(args, fixture, charts)


def score_worker(work):
    return _worker_scorer(work)


def collect_rows(results):
    rows = []
    for row in results:
        rows.append(row)
        print(f"{row['id']}: scored {len(row['build_sha256'])} frozen camera/depth arms", flush=True)
    return rows


def run(args):
    started = perf_counter()
    check_hash(args.snapshot, SNAPSHOT_SHA256)
    fixture = args.fixture_root / "frames" / transfer.DATASET
    entries, release = transfer.read_snapshot(fixture, args.snapshot)
    field_receipt = transfer.read(args.cache / "receipt.json")
    transfer.require_cache_provenance(field_receipt, args.snapshot)
    fields = transfer.unique_rows(field_receipt["frames"])
    if fields.keys() != {entry["id"] for entry in entries}:
        raise ValueError("Field cache does not match the frozen nonsealed panel")
    charts = chart_receipt(args.charts, entries) if args.charts else None
    ruler_code = None
    if charts is not None:
        from evaluation.texture_metric_scale import estimate_metric_scale
        ruler_code = digest(Path(estimate_metric_scale.__code__.co_filename))
    work = [(entry, fields[entry["id"]], release[entry["id"]]) for entry in entries]
    workers = min(args.workers, len(work))
    if workers == 1:
        scorer = load_frame_scorer(args, fixture, charts)
        rows = collect_rows(map(scorer, work))
    else:
        with ProcessPoolExecutor(max_workers=workers, initializer=initialize_worker,
                                 initargs=(args, fixture, charts)) as executor:
            rows = collect_rows(executor.map(score_worker, work))
    return dict(
        scope="Two-pose control" if args.pose_only else "Frozen 2×2 pose and metric-depth factorial",
        scoring="One ordinary position-overlap translation per unfiltered arm. Equal-output controls preserve "
                "each arm's unfiltered translation and keep the minimum source output count over included arms, "
                "ranking candidates by exact-XYZ support, RGB confidence and integer coordinates.",
        depth_score="Compare one median predicted forward depth per actual photographed owner using identical valid "
                    "source foreground patches in every arm. True labels are opened after source decoding.",
        ruler_rule="Use the source-derived intercept without changing slope or depending on pose. Accepted rulers use "
                   "positive inverse depth and a broad 4–128 block guard. Abstention exactly preserves affine depth.",
        parameters=dict(wide_yaw_offsets_degrees=WIDE_YAW_OFFSETS, wide_pitch_absolute_degrees=WIDE_ABSOLUTE_PITCHES,
                        ruler_depth_bounds_blocks=RULER_CLIP_BLOCKS),
        provenance=dict(snapshot=SNAPSHOT_SHA256, cache_receipt=digest(args.cache / "receipt.json"),
                        baseline=BASELINE_SHA256, camera=CAMERA_SHA256, calibration=CALIBRATION_SHA256,
                        evaluator=digest(Path(__file__)), ruler_code=ruler_code,
                        chart_receipt=digest(args.charts / "receipt.json") if charts else None),
        frames=rows, results=dict(all_nonsealed=transfer.breakouts(rows, report_panel), **{
            split: transfer.breakouts([row for row in rows if row["split"] == split], report_panel)
            for split in transfer.FAMILIES_BY_SPLIT}), elapsed_seconds=perf_counter() - started,
        device="cpu", workers=workers, torch=str(torch.__version__), numpy=np.__version__,
    )


def self_test():
    affine = np.array([[30., 32., 35., 30.]])
    raw = np.array([[.01, .002, .001, .3]])
    valid = np.array([[True, True, False, True]])
    assert ruler_depth(affine, raw, valid, 1, {"applied": False}) is affine
    adjusted = ruler_depth(affine, raw, valid, 1, dict(applied=True, intercept=.001))
    np.testing.assert_allclose(adjusted, [[1/.011, 128, 35, 4]])
    assert adjusted[0, 0] > 32.65
    try:
        ruler_depth(affine, raw, valid, 1, dict(applied=True, intercept=-.002))
    except ValueError:
        pass
    else:
        raise AssertionError("Accepted ruler depth must be positive")


def main():
    if sys.argv[1:] == ["--self-test"]:
        self_test()
        print("Ruler abstention, beyond-affine metric range and positivity checks passed")
        return
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("fixture-root", "snapshot", "cache", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--pose-only", action="store_true")
    mode.add_argument("--charts", type=Path)
    parser.add_argument("--camera-run", default=Path("runs/camera-pilot"), type=Path)
    parser.add_argument("--workers", type=int, default=1,
                        help="number of independent CPU frame scorers, default %(default)s")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    if args.out.exists():
        parser.error("Use a fresh private factorial score path")
    result = run(args)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
