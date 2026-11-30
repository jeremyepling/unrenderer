"""Measure placement-aware scalar depth-offset headroom on two frozen development folds."""

import argparse
from collections import Counter
from functools import partial
from math import prod
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import torch

from evaluation.calibrated_depth_pilot import (
    BASELINE_SHA256, CAMERA_SHA256, V1_MODEL_SHA256, check_hash, invert, medians, read_camera, reference_groups,
)
from evaluation.calibrated_depth_support import CALIBRATION_SHA256, read_development_depth, read_frozen_calibration
from evaluation.camera_relative_pilot import DEVELOPMENT_SHA256, TRAIN_SHA256, cohort, common_checkpoint_settings
from evaluation.depth_prior_pilot import (
    SECONDARY_CACHE_SHA256, SECONDARY_RECEIPT_SHA256, budget_filters, fixed_score, read, secondary_depth,
    secondary_receipts,
)
from evaluation.material_swap import fingerprint
from evaluation.pretrained_depth_global_shift import GLOBAL, REFERENCE, get_maps, shifted_field
from evaluation.pretrained_lattice_phase import located_sets, preservation
from evaluation.score import score
from evaluation.secondary_depth_check import SECONDARY_SHA256
from evaluation.training_report import summarize
from evaluation.v1_hybrid_pilot import winner_support
from training.camera_relative import SAMPLE_INDEX
from training.dataset import digest, frame
from unrenderer.camera_relative import PATCH_SIZE, build_from_centers, load_reader, patch_rays
from unrenderer.native import NativeReader


MEDIAN_ARCHIVE_SHA = "c50bb4a132a9da8d11d1f542cd3642a53ed8791ffd0e3efbf55b0730fc94f6cc"
OFFSET_LEVELS = (0.0, -.5, .5, -1., 1., -2., 2., -3., 3., -4., 4.)
MEDIAN = "reference_median"
BASE = "offset_00"
POLICIES = ("raw_ordinary", "raw_fixed", "equal_ordinary", "equal_fixed")
CHOOSERS = ("best_owner_id", "best_owner", "best_owner_id_no_extra_increase")
SCORE_COLUMNS = ("registration", "correct", "missing", "extras", "correct_id", "own", "own_id")


def translation(build, truth):
    """Find the ordinary position-only shift with the same lexicographic tie break."""
    if not build["blocks"] or not truth:
        return [0, 0, 0]
    source = np.asarray([block["xyz"] for block in build["blocks"]], dtype=np.int64)
    target = np.asarray(list(truth), dtype=np.int64)
    source_max, target_min = source.max(0), target.min(0)
    extent = tuple(np.ptp(source, axis=0) + np.ptp(target, axis=0) + 1)
    if prod(map(int, extent)) > 2_000_000:
        visible = {i: dict(xyz_world=point, block_id=material) for i, (point, material) in enumerate(truth.items())}
        return list(score(build, visible)["registration"])
    # Each difference fits the enclosing 3D window. Row-major indices preserve XYZ order on a tie.
    stride = np.array([extent[1] * extent[2], extent[2], 1])
    source_code = (source_max - source) @ stride
    target_code = (target - target_min) @ stride
    best = np.bincount(np.add.outer(target_code, source_code).ravel()).argmax()
    return (np.unravel_index(best, extent) + target_min - source_max).tolist()


def select(grid, rows, kind, offsets):
    base_extras = rows[BASE]["extras"]
    eligible = [key for key in grid if kind != "best_owner_id_no_extra_increase" or rows[key]["extras"] <= base_extras]
    fields = (("own", "own_id", "correct", "correct_id") if kind == "best_owner"
              else ("own_id", "own", "correct_id", "correct"))
    return max(eligible, key=lambda key: (
        *(rows[key][field] for field in fields), -rows[key]["extras"], -abs(offsets[key]), key == BASE
    ))


def build_with_support(depth, ray, rotation, ids, confidence, valid, materials):
    centers = invert(ray, depth, rotation)
    if not np.array_equal(valid, (ids > 0) & np.isfinite(confidence) & np.isfinite(centers).all(-1)):
        raise ValueError("Changed the frozen foreground mask")
    build = build_from_centers(centers, ids, confidence, materials)
    return build, winner_support(build, centers, ids, confidence)


def reference_ray(owners, visible, valid, ray, camera, rotation):
    sampled = owners[SAMPLE_INDEX::PATCH_SIZE, SAMPLE_INDEX::PATCH_SIZE]
    known = valid & (sampled > 0)
    faces, inverse = np.unique(sampled[known], return_inverse=True)
    xyz = np.asarray([visible[face]["xyz_world"] for face in faces], dtype=np.float64) + .5
    camera_centers = (xyz - camera["eye_world"]) @ rotation.T
    if not (np.isfinite(camera_centers).all() and (camera_centers[:, 2] > 0).all()):
        raise ValueError("Known foreground targets must project in front of the reference camera")
    updated = ray.copy()
    updated[known] = (camera_centers[:, :2] / camera_centers[:, 2:])[inverse]
    return updated


def score_options(entry, builds, filtered, owners, visible, truth, prior):
    rows = {policy: {} for policy in POLICIES}
    fixed = prior["registration"]
    for key, build in builds.items():
        candidate_shift = translation(build, truth)
        limited = filtered[key]["equal_output_count"]
        for policy, candidate, shift in (("raw_ordinary", build, candidate_shift), ("raw_fixed", build, fixed),
                                         ("equal_ordinary", limited, candidate_shift), ("equal_fixed", limited, fixed)):
            rows[policy][key] = fixed_score(entry, candidate, owners, visible, truth, shift)
    if rows["raw_ordinary"][BASE] != prior or rows["raw_fixed"][BASE] != prior:
        raise ValueError(f"Ordinary and fixed baseline scores must reproduce the archived affine build for {entry['id']}")
    return rows


def evaluate_frame(args, entry, split, read_field, archive, old_median, model, reader, saved, rays, fit, bounds, grid):
    name = entry["id"]
    rgb = args.root / "frames" / name / "rgb.png"
    ids, confidence, valid, ray, rotation, affine, _ = get_maps(
        rgb, read_field(entry, rgb), model, reader, saved, rays, fit)
    decode = partial(build_with_support, ids=ids, confidence=confidence, valid=valid, materials=saved["materials"])
    builds, weights, offsets, depths = {}, {}, {}, {}
    for key, value in grid.items():
        depths[key], offsets[key] = shifted_field(affine, valid, value, bounds)
        builds[key], weights[key] = decode(depths[key], ray, rotation)

    # All bank candidates are complete before labels enter. The remaining arms are references.
    _, owners, visible = frame(args.root, entry, split)
    truth = {tuple(block["xyz_world"]): block["block_id"] for block in visible.values()}
    camera = read_camera(rgb)
    target, groups = reference_groups(owners, visible, camera, valid)
    owner_depth = medians(affine, groups)
    correction = float(np.median(target - owner_depth))
    depths[MEDIAN], offsets[MEDIAN] = shifted_field(affine, valid, correction, bounds)
    builds[MEDIAN], weights[MEDIAN] = decode(depths[MEDIAN], ray, rotation)
    if (offsets[MEDIAN] != old_median["reference_applied_shift_blocks"]
            or fingerprint(builds[MEDIAN]) != old_median["build_sha256"][REFERENCE]
            or fingerprint(builds[BASE]) != old_median["build_sha256"][GLOBAL]):
        raise ValueError(f"Previously measured affine and true median builds must replay exactly on {name}")
    exact_rotation = np.asarray(camera["world_to_camera_rotation"])
    exact_ray = reference_ray(owners, visible, valid, ray, camera, exact_rotation)
    geometry = {
        "reference_pose": (affine, ray, exact_rotation),
        "reference_ray": (affine, exact_ray, rotation),
        "reference_pose_ray": (affine, exact_ray, exact_rotation),
        "reference_pose_ray_and_median": (depths[MEDIAN], exact_ray, exact_rotation),
    }
    for key, (depth, selected_ray, selected_rotation) in geometry.items():
        builds[key], weights[key] = decode(depth, selected_ray, selected_rotation)
    budget, filtered, _ = budget_filters(builds, weights)
    rows = score_options(entry, builds, filtered, owners, visible, truth, archive[name])

    errors = {key: np.abs(owner_depth + offset - target) for key, offset in offsets.items()}
    nearest_grid = min(grid, key=lambda key: (float(errors[key].mean()), abs(offsets[key]), key != BASE))
    chosen = {policy: {kind: select(grid, scores, kind, offsets) for kind in CHOOSERS} for policy, scores in rows.items()}
    changes = {}
    for choice_policy, selections in chosen.items():
        use_equal = choice_policy.startswith("equal")
        candidates = {key: filtered[key]["equal_output_count"] for key in builds} if use_equal else builds
        shifts = {key: row["registration"] for key, row in rows[choice_policy].items()}
        before = located_sets(candidates[BASE], owners, visible, truth, shifts[BASE])
        changes[choice_policy] = {kind: preservation(before, located_sets(
            candidates[key], owners, visible, truth, shifts[key])) for kind, key in selections.items()}
    scores = {key: {policy: [by_candidate[key][column] for column in SCORE_COLUMNS]
                    for policy, by_candidate in rows.items()} for key in builds}
    row = dict(**entry, depth_sha256=old_median["depth_sha256"], common_valid_patches=int(valid.sum()),
               owner_samples=len(groups), equal_output_count=budget,
               offsets_blocks=offsets, candidate_scores=scores, best_grid_depth_error=nearest_grid,
               depth_mae_blocks={key: float(values.mean()) for key, values in errors.items()},
               median_depth_absolute_error_blocks={key: float(np.median(values)) for key, values in errors.items()},
               selected=chosen, winner_preservation=changes)
    print(f"{name}: {len(builds)} options; equal-count {budget}/{len(builds[BASE]['blocks'])}; "
          f"ordinary own+ID {rows['raw_ordinary'][BASE]['own_id']} to "
          f"{rows['raw_ordinary'][chosen['raw_ordinary']['best_owner_id']]['own_id']}", flush=True)
    return row, rows


def aggregate(frames, keys):
    families = sorted({receipt["family"] for receipt, _ in frames})

    def score_choices(select_key):
        return {policy: dict(**summarize([rows[policy][select_key(receipt)] for receipt, rows in frames]),
                            families={family: summarize([rows[policy][select_key(receipt)] for receipt, rows in frames
                                                         if receipt["family"] == family]) for family in families})
                for policy in POLICIES}

    by_choice = {}
    for policy in POLICIES:
        by_choice[policy] = {}
        for kind in CHOOSERS:
            select_key = lambda receipt: receipt["selected"][policy][kind]
            before = [rows[policy][BASE] for _, rows in frames]
            after = [rows[policy][select_key(receipt)] for receipt, rows in frames]
            changes = {metric: Counter() for metric in ("correct", "own", "correct_id", "own_id", "extras", "source_winners")}
            for receipt, _ in frames:
                for metric, counts in receipt["winner_preservation"][policy][kind].items():
                    changes[metric].update(counts)
            by_choice[policy][kind] = dict(
                candidate_histogram=Counter(select_key(receipt) for receipt, _ in frames),
                depth_mae_improvement_images=sum(receipt["depth_mae_blocks"][select_key(receipt)] <
                                                 receipt["depth_mae_blocks"][BASE] for receipt, _ in frames),
                agrees_with_best_grid_depth_images=sum(select_key(receipt) == receipt["best_grid_depth_error"]
                                                       for receipt, _ in frames),
                changed_ordinary_registrations=sum(a["registration"] != b["registration"] for a, b in zip(before, after)),
                preservation=changes, scores=score_choices(select_key),
            )
    return dict(tested_frames=len(frames), frames=[receipt for receipt, _ in frames],
                per_option={**{key: score_choices(lambda receipt: key) for key in keys},
                            "best_grid_depth_error": score_choices(lambda receipt: receipt["best_grid_depth_error"])},
                selected=by_choice,
                common_count_total=sum(receipt["equal_output_count"] for receipt, _ in frames))


@torch.inference_mode()
def analyze(args):
    start = perf_counter()
    torch.set_num_threads(1)
    artifact_hashes = {name: check_hash(getattr(args, name), expected) for name, expected in (
        ("primary", DEVELOPMENT_SHA256), ("secondary", SECONDARY_SHA256), ("median_archive", MEDIAN_ARCHIVE_SHA))}
    primary, secondary = map(cohort, (args.primary, args.secondary))
    if len(primary) != 16 or len(secondary) != 16 or {row["family"] for row in primary} & {row["family"] for row in secondary}:
        raise ValueError("Expected two disjoint frozen development folds")
    prior = args.camera_run
    baseline_sha = check_hash(prior / "baseline.pt", BASELINE_SHA256)
    camera_sha = check_hash(prior / "camera.pt", CAMERA_SHA256)
    fit, primary_archive, primary_metadata = read_frozen_calibration(prior / "calibrated-depth.json")
    secondary_cache = prior / "source-depth-secondary"
    secondary_archive, secondary_metadata = secondary_receipts(secondary_cache, prior / "secondary-depth.json", secondary)
    weights = torch.load(prior / "baseline.pt", map_location="cpu", weights_only=True)
    reader, saved = load_reader(prior / "camera.pt")
    common_checkpoint_settings(weights, saved, TRAIN_SHA256)
    model = NativeReader(len(weights["materials"])).eval()
    model.load_state_dict(weights["weights"])
    rays = patch_rays(saved["size"], np.asarray(saved["intrinsic"]))
    previous = read(args.median_archive)
    bounds = tuple(previous["fit"]["source_target_shift_bounds_blocks"])
    grid = {f"offset_{i:02}": value for i, value in enumerate((*OFFSET_LEVELS, *bounds))}
    folds = {}
    for role, entries, split, original, metadata, read_map in (
        ("primary", primary, "train", primary_archive, primary_metadata, partial(read_development_depth, prior / "v1-full")),
        ("secondary", secondary, "validation", secondary_archive, secondary_metadata, partial(secondary_depth, secondary_cache)),
    ):
        if args.fold not in ("both", role):
            continue
        fold_start = perf_counter()
        frozen_median = {row["id"]: row for row in previous["folds"][role]["frames"]}
        panel = entries[:1] if args.smoke else entries
        rows = [
            evaluate_frame(args, entry, split, lambda entry, rgb: read_map(entry, rgb, metadata[entry["id"]]),
                           original[GLOBAL], frozen_median[entry["id"]], model, reader, saved, rays, fit, bounds, grid)
            for entry in panel]
        keys = rows[0][1]["raw_ordinary"].keys()
        folds[role] = dict(**aggregate(rows, keys), producer_split=split, elapsed_seconds=perf_counter() - fold_start)
        summary = folds[role]["selected"]["equal_ordinary"]["best_owner_id_no_extra_increase"]["scores"]["equal_ordinary"]
        baseline = folds[role]["per_option"][BASE]["equal_ordinary"]
        print(f"{role} complete in {folds[role]['elapsed_seconds']:.2f} s: equal-count, no extra increase, "
              f"ordinary own+ID {baseline['own_id']} to {summary['own_id']}", flush=True)
    return dict(scope="CPU, inference only. Candidate generation freezes the 13 constant depth offsets before labels, "
                      "plus the true bounded median replay and reference-only pose/ray substitutions.",
                offsets_blocks=grid, train_bounds_blocks=bounds, score_columns=SCORE_COLUMNS,
                objective="Select over source bank with target scores only. Best owner+ID uses exact photographed "
                          "owner and ID then photographed owner then typed coordinate then coordinate and fewer extras. "
                          "Best owner reverses the first two and the next two terms. The no-extra choice forbids any "
                          "per-image increase. Absolute offset and zero break ties.",
                alignment="Ordinary uses exact maximum-overlap integer translation and keeps that candidate's "
                          "unfiltered translation for its filtered build. Fixed uses frozen affine translation throughout.",
                budget="Equal-output count is the per-image minimum output among the bank, true median and geometry "
                       "references. Use same source vote-count, material confidence and coordinate prefix ordering.",
                artifact_sha256=dict(**artifact_hashes, baseline=baseline_sha, challenger=camera_sha,
                                     calibration=CALIBRATION_SHA256, depth_model=V1_MODEL_SHA256,
                                     secondary_cache=SECONDARY_CACHE_SHA256, secondary_control=SECONDARY_RECEIPT_SHA256,
                                     evaluator=digest(Path(__file__))),
                folds=folds, torch=str(torch.__version__), numpy=np.__version__, elapsed_seconds=perf_counter() - start)


def self_test():
    generator = np.random.default_rng(17)
    for _ in range(20):
        coords = np.unique(generator.integers(-6, 8, (20, 3)), axis=0)
        positions = np.unique(generator.integers(-4, 9, (31, 3)), axis=0) + (500, 60, 290)
        build = dict(blocks=[dict(xyz=point.tolist(), block_id="stone") for point in coords])
        truth = {tuple(point.tolist()): "stone" for point in positions}
        visible = {i: dict(xyz_world=point, block_id=material) for i, (point, material) in enumerate(truth.items())}
        assert translation(build, truth) == list(score(build, visible)["registration"])
    row = dict(own_id=3, own=4, correct_id=7, correct=8, extras=1)
    scores = {BASE: row, "different": dict(row, own_id=4, extras=2), "equal": row}
    offsets = {BASE: 0, "different": -1, "equal": 1}
    assert select(scores, scores, "best_owner_id", offsets) == "different"
    assert select(scores, scores, "best_owner_id_no_extra_increase", offsets) == BASE
    assert translation(dict(blocks=[]), truth) == [0, 0, 0]


def main():
    if sys.argv[1:] == ["--self-test"]:
        self_test()
        print("Exact translation, zero tie, and no-extra chooser controls passed")
        return
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "camera-run", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--primary", type=Path, default=Path("datasets/camera-relative/development.json"))
    parser.add_argument("--secondary", type=Path, default=Path("datasets/camera-relative/secondary.json"))
    parser.add_argument("--median-archive", type=Path,
                        default=Path("experiments/pretrained-depth-prior/depth-global-shift.json"))
    parser.add_argument("--fold", choices=("both", "primary", "secondary"), default="both")
    parser.add_argument("--smoke", action="store_true", help="Score only the first frame of each requested fold.")
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Use a fresh output path")
    result = analyze(args)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
