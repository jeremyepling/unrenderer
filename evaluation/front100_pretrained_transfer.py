"""Confirm the frozen depth and normal-pose comparison on nonsealed Front 100 layouts."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import torch

from evaluation.calibrated_depth_pilot import (
    BASELINE_SHA256, CAMERA_SHA256, check_hash, invert, predicted_fields, score_build, substitute_depth,
)
from evaluation.calibrated_depth_support import CALIBRATION_SHA256, read_frozen_calibration
from evaluation.camera_relative_pilot import TRAIN_SHA256, common_checkpoint_settings, pose_angles, rotation_error
from evaluation.depth_prior_pilot import budget_filters, fixed_score
from evaluation.material_swap import fingerprint
from evaluation.pretrained_lattice_phase import located_sets, preservation
from evaluation.pretrained_normal_audit import DEPTH_SHA256, NORMAL_SHA256
from evaluation.pretrained_normal_pose import (
    MAX_AXIS_LOSS, MIN_LOSS_IMPROVEMENT, MIN_NORMAL_SAMPLES, NORMAL_STRIDE, PITCH_OFFSETS, YAW_OFFSETS, choose_rotation,
)
from evaluation.training_report import summarize
from evaluation.v1_hybrid_pilot import winner_support
from training.dataset import digest
from unrenderer.camera_relative import build_from_centers, load_reader, patch_rays, world_centers
from unrenderer.native import NativeReader


DATASET = "floating-front-100-v1"
RELEASE_SHA256 = "f3e416acdbd6e0fa171260997fcdf62a86bc0c42c001d3a16d13e3f0e3c01187"
LEGACY_REVISION = "fb1c5e76d3ac0a51cbe00b277de9b51a19db17e9"
FAMILIES_BY_SPLIT = {"train": 10, "validation": 2}
FRAMES_PER_FAMILY = 2
REFERENCE_FILES = ("camera.json", "labels.json", "labels.npz")
IMAGE_SIZE = (1440, 900)
EVIDENCE_SHAPE = (225, 360)
CAMERA_TOLERANCE_PIXELS = .005
ARMS = ("rgb_only", "depth_only", "normals_only", "depth_and_normals")
MODES = ("ordinary", "equal_output_count")
CONTRASTS = {
    "depth_at_rgb_pose": ("rgb_only", "depth_only"),
    "normals_at_raw_depth": ("rgb_only", "normals_only"),
    "normals_at_affine_depth": ("depth_only", "depth_and_normals"),
    "depth_at_normal_pose": ("normals_only", "depth_and_normals"),
    "combined_vs_rgb": ("rgb_only", "depth_and_normals"),
}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def unique_rows(rows):
    indexed = {row["id"]: row for row in rows}
    if len(indexed) != len(rows):
        raise ValueError("Duplicate frame IDs in a pinned snapshot or receipt")
    return indexed


def read_snapshot(fixture, snapshot):
    release = fixture / "manifest.json"
    check_hash(release, RELEASE_SHA256)
    operator = read(snapshot)
    if operator["release_manifest_sha256"] != RELEASE_SHA256:
        raise ValueError("Snapshot does not pin the installed Front 100 release")
    frozen = operator["frames"]
    if len(frozen) != sum(FAMILIES_BY_SPLIT.values()) * FRAMES_PER_FAMILY:
        raise ValueError("Expected 24 predeclared views from the nonsealed Front 100 cohorts")
    unique_rows(frozen)
    allowed = unique_rows([row for row in read(release)["frames"] if row["split"] in FAMILIES_BY_SPLIT])
    groups = {split: Counter() for split in FAMILIES_BY_SPLIT}
    seen_layouts = set()
    for row in frozen:
        official = allowed.get(row["id"])
        if official is None or any(row[key] != official[key] for key in ("split", "family", "files")):
            raise ValueError(f"Frame is outside the approved nonsealed release selection: {row['id']}")
        if (official["condition"] != "full" or official["lighting"] != "noon"
                or tuple(official["framing"]["image_size"]) != IMAGE_SIZE
                or official["layout"] in seen_layouts or not official["framing"]["accepted"]):
            raise ValueError(f"Expected one accepted native full-block noon view per layout: {row['id']}")
        groups[row["split"]][row["family"]] += 1
        seen_layouts.add(official["layout"])
        if read(fixture / row["id"] / "frame.json") != official:
            raise ValueError(f"Staged frame receipt differs from release metadata: {row['id']}")
    if any(len(group) != FAMILIES_BY_SPLIT[split] or set(group.values()) != {FRAMES_PER_FAMILY}
           for split, group in groups.items()) or groups["train"].keys() & groups["validation"].keys():
        raise ValueError("Expected two disjoint layouts per family with the declared release split allocation")
    return frozen, allowed


def load_source(fixture, cache, row, field):
    image = fixture / row["id"] / "rgb.png"
    rgb_sha = check_hash(image, row["files"]["rgb.png"])
    if field["rgb_sha256"] != rgb_sha:
        raise ValueError(f"Cached fields came from another RGB file: {row['id']}")
    path = cache / f"{row['id']}.npz"
    check_hash(path, field["field_sha256"])
    with np.load(path, allow_pickle=False) as file:
        normal, depth = file["normal"], file["depth"]
    if (normal.shape != (*EVIDENCE_SHAPE, 3) or depth.shape != EVIDENCE_SHAPE
            or not all(value.dtype == np.float32 and np.isfinite(value).all() for value in (normal, depth))):
        raise ValueError(f"Unexpected sampled normal and inverse-depth fields: {path}")
    return image, normal, depth.astype(np.float64, copy=False)


def load_reference(folder, entry, release, intrinsic):
    for asset in REFERENCE_FILES:
        check_hash(folder / asset, entry["files"][asset])
    labels = read(folder / "labels.json")
    camera = labels["camera"]
    orientation = np.asarray(camera["world_to_camera_rotation"], dtype=np.float64)
    intrinsics_error = float(np.max(np.abs(np.asarray(camera["K"]) - intrinsic)))
    if (labels["frame_id"] != entry["id"] or tuple(camera["image_size"]) != IMAGE_SIZE
            or camera["camera_axes"] != ["right", "down", "forward"]
            or camera["pixel_center_offset"] != [.5, .5] or camera["depth_unit"] != "blocks along camera forward"
            or not np.isfinite(intrinsics_error) or intrinsics_error > CAMERA_TOLERANCE_PIXELS
            or orientation.shape != (3, 3) or not np.allclose(orientation @ orientation.T, np.eye(3), atol=1e-6)
            or not np.isclose(np.linalg.det(orientation), 1, atol=1e-6)):
        raise ValueError(f"Reference camera does not match the frozen prediction convention: {entry['id']}")
    with np.load(folder / "labels.npz", allow_pickle=False) as file:
        owners = file["face_id"]
    if owners.shape != IMAGE_SIZE[::-1] or owners.dtype != np.uint16:
        raise ValueError(f"Expected a native first-hit uint16 face map: {entry['id']}")
    all_faces = unique_rows(labels["faces"])
    all_blocks = unique_rows(labels["blocks"])
    visible = {int(face): all_blocks[all_faces[int(face)]["block"]] for face in np.unique(owners) if face > 0}
    truth = {tuple(block["xyz_world"]): block["block_id"] for block in visible.values()}
    if (len({block["id"] for block in visible.values()}) != len(truth)
            or len(truth) != len(all_blocks) or len(truth) != release["counts"]["visible_blocks"]):
        raise ValueError(f"Visible-owner raster and release label counts disagree: {entry['id']}")
    return owners, visible, truth, orientation, intrinsics_error


def source_outputs(image, normal, raw_inverse, model, reader, saved, fit):
    intrinsic = np.asarray(saved["intrinsic"])
    rays = patch_rays(saved["size"], intrinsic)
    ids, confidence, votes, raw_depth, valid, center_ray, original = predicted_fields(image, model, reader, saved, rays)
    affine = substitute_depth(raw_inverse, raw_depth, valid, fit)[0]["v1_global_affine"]
    refined, pose_selection = choose_rotation(original, normal, valid)
    centers = dict(rgb_only=world_centers(votes, intrinsic, original), depth_only=invert(center_ray, affine, original),
                   normals_only=world_centers(votes, intrinsic, refined),
                   depth_and_normals=invert(center_ray, affine, refined))
    builds, support = {}, {}
    for arm, points in centers.items():
        if not np.array_equal(valid, (ids > 0) & np.isfinite(confidence) & np.isfinite(points).all(-1)):
            raise ValueError(f"{arm} modified frozen valid V2 foreground pixels: {image}")
        build = build_from_centers(points, ids, confidence, saved["materials"])
        builds[arm] = build
        support[arm] = winner_support(build, points, ids, confidence)
    if pose_selection["applied_offset_degrees"] == [0, 0] and (
            builds["rgb_only"] != builds["normals_only"] or builds["depth_only"] != builds["depth_and_normals"]):
        raise ValueError("Zero orientation change must reproduce the original decoder")
    budget, filtered, _ = budget_filters(builds, support)
    return builds, {arm: filtered[arm]["equal_output_count"] for arm in ARMS}, budget, original, refined, pose_selection


def camera_metrics(rotation, target):
    error = (np.asarray(pose_angles(rotation)) - pose_angles(target) + 180) % 360 - 180
    return dict(angle_error_degrees=rotation_error(rotation, target),
                yaw_error_degrees=float(error[0]), pitch_error_degrees=float(error[1]))


def covered_counts(stats, locations, truth, vocabulary):
    return dict(**stats, visible_blocks=len(truth),
                visible_blocks_in_vocabulary=sum(material in vocabulary for material in truth.values()),
                correct_in_vocabulary=sum(truth[point] in vocabulary for point in locations["correct"]),
                own_in_vocabulary=sum(truth[point] in vocabulary for point in locations["own"]))


def ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def report_scores(rows):
    counts = summarize(rows)
    for key in ("visible_blocks", "visible_blocks_in_vocabulary", "correct_in_vocabulary", "own_in_vocabulary"):
        counts[key] = sum(row[key] for row in rows)
    visible = counts["visible_blocks"]
    supported = counts["visible_blocks_in_vocabulary"]
    exact = counts["own_id"]
    counts.update(vocabulary_coverage=ratio(supported, visible), own_id_recall=ratio(exact, visible),
                  own_id_recall_in_vocabulary=ratio(exact, supported),
                  own_id_accuracy_at_covered_own_positions=ratio(exact, counts["own_in_vocabulary"]),
                  typed_position_recall=ratio(counts["correct_id"], visible),
                  typed_position_recall_in_vocabulary=ratio(counts["correct_id"], supported))
    return counts


def breakouts(records, report):
    families = sorted({row["family"] for row in records})
    return dict(overall=report(records), families={family: report([row for row in records if row["family"] == family])
                                                   for family in families})


def report_poses(rows):
    result = {}
    for arm in ("rgb", "normals"):
        fields = {axis: np.asarray([row["camera"][arm][f"{axis}_error_degrees"] for row in rows])
                  for axis in ("angle", "yaw", "pitch")}
        result[arm] = {axis: dict(mean=float(values.mean()), median=float(np.median(values)),
                                 mean_absolute=float(np.abs(values).mean())) for axis, values in fields.items()}
    old = np.asarray([row["camera"]["rgb"]["angle_error_degrees"] for row in rows])
    new = np.asarray([row["camera"]["normals"]["angle_error_degrees"] for row in rows])
    return dict(**result, refined_views=sum(row["pose_selection"]["reason"] == "applied" for row in rows),
                rotation_error_improved=int((new < old - 1e-8).sum()),
                rotation_error_worsened=int((new > old + 1e-8).sum()))


def rollup_pairs(rows, mode):
    total = {name: defaultdict(Counter) for name in CONTRASTS}
    for row in rows:
        for name, fields in row["paired"][mode].items():
            for key, values in fields.items():
                total[name][key].update(values)
    return total


def report_group(rows):
    arms = {mode: {arm: breakouts([row["scores"][mode][arm] for row in rows], report_scores) for arm in ARMS}
            for mode in MODES}
    paired, sensitivity = {}, {}
    for mode in MODES:
        paired[mode] = breakouts(rows, lambda subset: rollup_pairs(subset, mode))
        base_families = arms[mode]["rgb_only"]["families"]
        combined_families = arms[mode]["depth_and_normals"]["families"]
        gains = {family: combined["own_id"] - base_families[family]["own_id"]
                 for family, combined in combined_families.items()}
        peak = min(gains, key=lambda family: (-gains[family], family))
        omitted = peak if gains[peak] > 0 and len(gains) > 1 else None
        remainder = [row for row in rows if row["family"] != omitted]
        scores = {arm: report_scores([row["scores"][mode][arm] for row in remainder])
                  for arm in ("rgb_only", "depth_and_normals")}
        sensitivity[mode] = dict(excluded_family=omitted, excluded_own_id_gain=gains[omitted] if omitted else 0,
                                 retained_frames=len(remainder), scores=scores,
                                 own_id_gain=scores["depth_and_normals"]["own_id"] - scores["rgb_only"]["own_id"])
    return dict(frame_count=len(rows), scores=arms, paired=paired, camera=breakouts(rows, report_poses),
                combined_versus_rgb_leave_largest_gain_out=sensitivity)


def score_frame(entry, buildings, capped, owners, visible, truth, vocabulary):
    scores = {mode: {} for mode in MODES}
    sets = {mode: {} for mode in MODES}
    for arm, build in buildings.items():
        ordinary = score_build(entry, build, owners, visible)
        shift = ordinary["registration"]
        common_budget = fixed_score(entry, capped[arm], owners, visible, truth, shift)
        for mode, stats, variant in (("ordinary", ordinary, build), ("equal_output_count", common_budget, capped[arm])):
            locations = located_sets(variant, owners, visible, truth, shift)
            sets[mode][arm] = locations
            scores[mode][arm] = covered_counts(stats, locations, truth, vocabulary)
    changes = {mode: {name: preservation(sets[mode][before], sets[mode][after])
                      for name, (before, after) in CONTRASTS.items()} for mode in MODES}
    return scores, changes


@torch.inference_mode()
def run(args):
    torch.set_num_threads(1)
    started = perf_counter()
    fixture = args.fixture_root / "frames" / DATASET
    entries, release = read_snapshot(fixture, args.snapshot)
    fields_path = args.cache / "receipt.json"
    receipt = read(fields_path)
    require_cache_provenance(receipt, args.snapshot)
    fields = unique_rows(receipt["frames"])
    if fields.keys() != {row["id"] for row in entries}:
        raise ValueError("Field receipt must cover exactly the frozen nonsealed snapshot")
    run_dir = args.camera_run
    check_hash(run_dir / "camera.pt", CAMERA_SHA256)
    check_hash(run_dir / "baseline.pt", BASELINE_SHA256)
    fit, _, _ = read_frozen_calibration(run_dir / "calibrated-depth.json")
    weights = torch.load(run_dir / "baseline.pt", map_location="cpu", weights_only=True)
    model = NativeReader(len(weights["materials"])).eval()
    model.load_state_dict(weights["weights"])
    reader, saved = load_reader(run_dir / "camera.pt")
    common_checkpoint_settings(weights, saved, TRAIN_SHA256)
    vocabulary = frozenset(saved["materials"])
    intrinsic = np.asarray(saved["intrinsic"])
    rows = []
    for entry in entries:
        name = entry["id"]
        field = fields[name]
        start = perf_counter()
        image, normal, depth = load_source(fixture, args.cache, entry, field)
        loaded = perf_counter()
        builds, capped, budget, original, refined, selection = source_outputs(image, normal, depth, model, reader, saved, fit)
        built = perf_counter()

        # The four source builds, filter counts and normal-pose decisions are complete before labels enter.
        owners, visible, truth, reference, k_error = load_reference(fixture / name, entry, release[name], intrinsic)
        scores, paired = score_frame(entry, builds, capped, owners, visible, truth, vocabulary)
        rows.append(dict(
            id=name, family=entry["family"], split=entry["split"], rgb_sha256=field["rgb_sha256"],
            field_sha256=field["field_sha256"], pose_selection=selection, max_intrinsic_error_pixels=k_error,
            camera=dict(rgb=camera_metrics(original, reference), normals=camera_metrics(refined, reference)),
            equal_output_count=budget, build_sha256={arm: fingerprint(build) for arm, build in builds.items()},
            scores=scores, paired=paired, runtime_seconds=dict(cache_load=loaded - start, prediction=built - loaded,
                scoring=perf_counter() - built, cached_depth=field["depth_seconds"], cached_normal=field["normal_seconds"]),
        ))
        print(f"{name}: scored four fixed cells and equal-output controls", flush=True)
    runtime = {key: sum(row["runtime_seconds"][key] for row in rows) for key in rows[0]["runtime_seconds"]}
    return dict(
        scope="No-fit confirmation on predeclared nonsealed Front 100 full-block noon layouts, two per family.",
        cells="Cross raw V4 depth or frozen V1-affine inverse depth with original RGB or MoGe-refined upright pose. "
              "Every cell shares V4 center rays and intrinsics and the identical V2 foreground, confidence and ID logits.",
        registration="Ordinary score fits one position-only integer translation per whole unfiltered build. "
                     "Equal-output control uses each cell's original unfiltered translation, keeps the minimum "
                     "unfiltered output count in each image, and ranks by exact-XYZ votes, confidence and coordinates.",
        vocabulary_metrics="Conditional recalls use only visible targets in the frozen V2 material vocabulary. "
                           "Conditional own-ID accuracy uses the covered photographed owner-coordinate hits.",
        pose_rule=dict(yaw_offsets=YAW_OFFSETS, pitch_offsets=PITCH_OFFSETS, normal_stride=NORMAL_STRIDE,
                       minimum_samples=MIN_NORMAL_SAMPLES, axis_loss_cap=MAX_AXIS_LOSS,
                       minimum_improvement=MIN_LOSS_IMPROVEMENT),
        provenance=dict(snapshot=digest(args.snapshot), release=RELEASE_SHA256, cache_receipt=digest(fields_path),
                        baseline=BASELINE_SHA256, camera=CAMERA_SHA256, calibration=CALIBRATION_SHA256,
                        depth_model=DEPTH_SHA256, normal_model=NORMAL_SHA256, evaluator=digest(Path(__file__)),
                        pose_source=digest(Path(choose_rotation.__code__.co_filename))),
        vocabulary=sorted(vocabulary), frames=rows,
        results=dict(all_nonsealed=report_group(rows), **{split: report_group([row for row in rows if row["split"] == split])
                                                          for split in FAMILIES_BY_SPLIT}),
        runtime_seconds=dict(**runtime, elapsed=perf_counter() - started),
        torch=str(torch.__version__), numpy=np.__version__, device="cpu",
    )


def require_cache_provenance(receipt, snapshot):
    if (receipt["snapshot_sha256"] != digest(snapshot) or receipt["release_manifest_sha256"] != RELEASE_SHA256
            or receipt["legacy_revision"] != LEGACY_REVISION or receipt["complete"] is not True
            or receipt["model_sha256"] != dict(depth=DEPTH_SHA256, normal=NORMAL_SHA256)):
        raise ValueError("Cached source fields do not pin the same Front 100 snapshot and frozen model weights")
    preprocessing = dict(native_size=list(IMAGE_SIZE), sample_stride=4, sample_offset=2, dtype="float32",
                         renormalize_normals=False)
    if any(receipt["preprocessing"][key] != expected for key, expected in preprocessing.items()):
        raise ValueError("Cached source fields do not match the frozen native evidence preprocessing")


def self_test():
    assert ratio(1, 0) is None
    locations = dict(correct={(1, 0, 0), (2, 0, 0)}, own={(2, 0, 0)})
    truth = {(1, 0, 0): "unknown", (2, 0, 0): "obsidian", (3, 0, 0): "obsidian"}
    row = covered_counts(dict(correct=2, missing=1, extras=0, own=1, own_id=1, correct_id=1), locations,
                         truth, {"obsidian"})
    summary = report_scores([row])
    assert summary["vocabulary_coverage"] == 2 / 3 and summary["own_id_recall_in_vocabulary"] == .5
    assert summary["own_id_accuracy_at_covered_own_positions"] == 1
    from evaluation.pretrained_normal_pose import upright_rotation
    observed = camera_metrics(upright_rotation(179, -6), upright_rotation(-179, -3))
    assert abs(observed["yaw_error_degrees"] + 2) < 1e-10 and abs(observed["pitch_error_degrees"] + 3) < 1e-10
    entry = dict(id="synthetic", family="a")
    owners = np.array([[1, 2]], dtype=np.uint16)
    visible = {1: dict(xyz_world=(1, 0, 0), block_id="unknown"),
               2: dict(xyz_world=(2, 0, 0), block_id="obsidian")}
    tiny_truth = {block["xyz_world"]: block["block_id"] for block in visible.values()}
    blocks = [dict(xyz=(0, 0, 0), block_id="unknown", evidence_xy=[0, 0]),
              dict(xyz=(1, 0, 0), block_id="obsidian", evidence_xy=[1, 0])]
    build = dict(evidence_size=[2, 1], blocks=blocks)
    cap = dict(build, blocks=blocks[1:])
    scores, paired = score_frame(entry, {arm: build for arm in ARMS}, {arm: cap for arm in ARMS},
                                 owners, visible, tiny_truth, set(tiny_truth.values()))
    natural = scores["ordinary"]["rgb_only"]
    budget = scores["equal_output_count"]["rgb_only"]
    assert natural["registration"] == budget["registration"] == (1, 0, 0)
    assert (natural["own_id"], budget["own_id"]) == (2, 1)
    assert paired["equal_output_count"]["combined_vs_rgb"]["own_id"] == dict(kept=1, lost=0, gained=0)
    report = report_group([dict(**entry, scores=scores, paired=paired,
                                camera=dict(rgb=observed, normals=observed), pose_selection=dict(reason="unchanged"))])
    assert report["combined_versus_rgb_leave_largest_gain_out"]["ordinary"]["excluded_family"] is None


def main():
    if sys.argv[1:] == ["--self-test"]:
        self_test()
        print("Synthetic coverage, camera signs, fixed-budget registration and paired reporting checks passed")
        return
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("fixture-root", "snapshot", "cache", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--camera-run", type=Path, default=Path("runs/camera-pilot"))
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Use a fresh private transfer receipt path")
    result = run(args)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
