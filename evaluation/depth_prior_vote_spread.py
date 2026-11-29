"""Trace same-owner coordinate spread under each frozen depth substitution."""

import argparse
from collections import Counter
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from evaluation.calibrated_depth_pilot import (
    BASELINE_SHA256, CAMERA_SHA256, check_hash, invert, predicted_fields, read_camera,
    reference_groups, substitute_depth,
)
from evaluation.calibrated_depth_support import read_development_depth, read_frozen_calibration
from evaluation.camera_relative_pilot import DEVELOPMENT_SHA256, cohort
from evaluation.depth_prior_pilot import (
    ARMS, CONTROLS, fixed_score, read, secondary_depth, secondary_receipts, verify_heads,
)
from evaluation.material_swap import fingerprint
from evaluation.secondary_depth_check import SECONDARY_SHA256
from evaluation.training_report import summarize
from training.camera_relative import SAMPLE_INDEX
from training.dataset import digest, frame
from unrenderer.camera_relative import PATCH_SIZE, build_from_centers, load_reader, patch_rays, world_centers
from unrenderer.depth_prior import depth_features, load_depth_heads, predict_head_depths
from unrenderer.native import NativeReader, native_rgb


OWNER_COUNTS = ("owner_groups", "multiple_xyz", "any_true_xyz", "any_true_xyz_and_id",
                "strongest_own_patch_at_true_xyz", "median_would_reach_true_xyz")
OWNER_ARRAYS = ("depth_mad", "unique_xyz", "largest_xyz_vote_fraction")


def rounded_votes(centers, valid, confidence):
    samples = centers[valid]
    anchor = samples[confidence[valid].argmax()]
    rounded = np.zeros((valid.size, 3), dtype=np.int64)
    rounded[valid.ravel()] = np.rint(samples - anchor).astype(np.int64)
    return anchor, rounded


def collapse_owners(arm_depth, centers, valid, ids, confidence, groups, owner_codes, truth, registration):
    anchor, points = rounded_votes(centers, valid, confidence)
    grouped = points.copy()
    retained = valid.ravel().copy()
    flat_confidence, flat_ids, flat_depth = confidence.ravel(), ids.ravel(), arm_depth.ravel()
    flat_centers = centers.reshape((-1, 3))
    counts = Counter({key: 0 for key in OWNER_COUNTS})
    diagnostics = {key: [] for key in OWNER_ARRAYS}
    shift = np.asarray(registration)
    for patches, owner in zip(groups, owner_codes, strict=True):
        reference = np.asarray(owner["xyz_world"]) - shift
        true_votes = (points[patches] == reference).all(axis=-1)
        if sum(true_votes) and tuple(owner["xyz_world"]) not in truth:
            raise ValueError("Photographed-owner group does not match visible truth")
        depth = flat_depth[patches]
        largest = np.unique(points[patches], axis=0, return_counts=True)[1]
        strongest = patches[flat_confidence[patches].argmax()]
        collapsed = np.rint(np.median(flat_centers[patches], axis=0) - anchor).astype(np.int64)
        counts["owner_groups"] += 1
        counts["multiple_xyz"] += len(largest) > 1
        counts["any_true_xyz"] += bool(true_votes.any())
        counts["any_true_xyz_and_id"] += bool((true_votes & (flat_ids[patches] == owner["material_index"])).any())
        counts["strongest_own_patch_at_true_xyz"] += bool((points[strongest] == reference).all())
        counts["median_would_reach_true_xyz"] += bool((collapsed == reference).all())
        diagnostics["depth_mad"].append(float(np.median(np.abs(depth - np.median(depth)))))
        diagnostics["unique_xyz"].append(len(largest))
        diagnostics["largest_xyz_vote_fraction"].append(float(largest.max() / len(patches)))
        retained[patches] = False
        retained[strongest] = True
        grouped[strongest] = collapsed
    return grouped, retained, dict(counts), diagnostics


def decode_collapsed(points, retained, ids, confidence, materials):
    height, width = ids.shape
    selected = np.flatnonzero(retained)
    blocks = {}
    for index, xyz in zip(selected.tolist(), points[selected].tolist(), strict=True):
        y, x = divmod(index, width)
        coordinate = tuple(xyz)
        score = float(confidence[y, x])
        if coordinate not in blocks or score > blocks[coordinate]["material_score"]:
            blocks[coordinate] = dict(xyz=coordinate, block_id=materials[int(ids[y, x]) - 1],
                                      evidence_xy=[x, y], material_score=score)
    return dict(version=1, evidence_size=[width, height], blocks=list(blocks.values()))


def rollup(arrays, counts):
    return dict(**counts, median_within_owner_depth_mad_blocks=float(np.median(arrays["depth_mad"])),
                median_unique_xyz_per_owner=float(np.median(arrays["unique_xyz"])),
                total_unique_xyz_by_owner=sum(arrays["unique_xyz"]),
                median_largest_xyz_vote_fraction=float(np.median(arrays["largest_xyz_vote_fraction"])),
                any_true_xyz_fraction=counts["any_true_xyz"] / counts["owner_groups"])


def summarize_arm(records):
    totals = Counter()
    arrays = {key: [] for key in OWNER_ARRAYS}
    frames = []
    for row, counts, details in records:
        totals.update(counts)
        for key in OWNER_ARRAYS:
            arrays[key].extend(details[key])
        frames.append(dict(**row, **rollup(details, counts)))
    return dict(**rollup(arrays, totals),
                original=summarize([row["original"] for row in frames]),
                grouping_oracle=summarize([row["grouping_oracle"] for row in frames]), frames=frames)


def evaluate_fold(root, entries, split, archived, field_rows, read_field, baseline, camera, saved, heads,
                  head_settings, fit):
    intrinsic = np.asarray(saved["intrinsic"])
    rays = patch_rays(saved["size"], intrinsic)
    materials = saved["materials"]
    material_index = {material: index + 1 for index, material in enumerate(materials)}
    frame_receipts = {row["id"]: row for row in archived["frames"]}
    score_rows = {arm: {row["id"]: row for row in archived["arms"][arm]["builds"]["unfiltered"]["frames"]}
                  for arm in ARMS}
    records = {arm: [] for arm in ARMS}
    for entry in entries:
        name = entry["id"]
        image = root / "frames" / name / "rgb.png"
        field = field_rows[name]
        raw = read_field(entry, image, field)
        ids, confidence, votes, base_depth, valid, ray, rotation = predicted_fields(image, baseline, camera, saved, rays)
        prior, _ = substitute_depth(raw, base_depth, valid, fit)
        features = depth_features(native_rgb(image), votes, ray, confidence, rotation, raw, head_settings)
        depths = {**{arm: prior[arm] for arm in CONTROLS}, **predict_head_depths(heads, features, base_depth, valid)}
        centers = {arm: (world_centers(votes, intrinsic, rotation) if arm == "learned_depth"
                         else invert(ray, depth, rotation)) for arm, depth in depths.items()}
        builds = {arm: build_from_centers(center, ids, confidence, materials) for arm, center in centers.items()}
        for arm, build in builds.items():
            if fingerprint(build) != frame_receipts[name]["unfiltered_build_sha256"][arm]:
                raise ValueError(f"Frozen unfiltered source output did not replay: {arm} on {name}")
            if not np.array_equal(valid, (ids > 0) & np.isfinite(confidence) & np.isfinite(centers[arm]).all(-1)):
                raise ValueError(f"Arm changed common valid baseline foreground: {arm} on {name}")

        # Source outputs and camera settings are fixed before these labels are opened.
        _, owners, visible = frame(root, entry, split)
        truth = {tuple(block["xyz_world"]): block["block_id"] for block in visible.values()}
        _, groups = reference_groups(owners, visible, read_camera(image), valid)
        sampled = owners[SAMPLE_INDEX::PATCH_SIZE, SAMPLE_INDEX::PATCH_SIZE].ravel()
        owner_codes = [visible[int(sampled[patches[0]])] for patches in groups]
        owner_codes = [dict(block, material_index=material_index.get(block["block_id"], -1)) for block in owner_codes]
        background_foreground = valid.ravel() & (sampled == 0)
        for arm, build in builds.items():
            previous = score_rows[arm][name]
            shift = previous["registration"]
            baseline_score = fixed_score(entry, build, owners, visible, truth, shift)
            if baseline_score != previous:
                raise ValueError(f"Archived score disagrees with fixed translation replay: {arm} on {name}")
            points, kept, counts, details = collapse_owners(depths[arm], centers[arm], valid, ids, confidence,
                                                            groups, owner_codes, truth, shift)
            if not np.array_equal(kept, background_foreground | (kept & (sampled > 0))):
                raise ValueError("Reference grouping changed background-labelled foreground presence")
            oracle = decode_collapsed(points, kept, ids, confidence, materials)
            grouped_score = fixed_score(entry, oracle, owners, visible, truth, shift)
            row = dict(id=name, family=entry["family"], original=baseline_score, grouping_oracle=grouped_score,
                       original_votes=int(valid.sum()), grouping_oracle_votes=int(kept.sum()),
                       preserved_unlabelled_foreground_votes=int(background_foreground.sum()))
            records[arm].append((row, counts, details))
        print(f"{split} {name}: audited {len(groups)} owners on shared support", flush=True)
    families = sorted({entry["family"] for entry in entries})
    result = {}
    for arm, rows in records.items():
        result[arm] = summarize_arm(rows)
        result[arm]["families"] = {family: summarize_arm([row for row in rows if row[0]["family"] == family])
                                    for family in families}
    return result


@torch.inference_mode()
def analyze(args):
    start = perf_counter()
    torch.set_num_threads(1)
    archived = read(args.scores)
    camera_run = args.camera_run
    check_hash(args.primary, DEVELOPMENT_SHA256)
    check_hash(args.secondary, SECONDARY_SHA256)
    for key, path in (("primary", args.primary), ("secondary", args.secondary), ("head_checkpoint", args.heads)):
        check_hash(path, archived["artifact_sha256"][key])
    baseline_path, camera_path = camera_run / "baseline.pt", camera_run / "camera.pt"
    for path, expected in ((baseline_path, BASELINE_SHA256), (camera_path, CAMERA_SHA256)):
        check_hash(path, expected)
    primary, secondary = cohort(args.primary), cohort(args.secondary)
    fit, _, primary_fields = read_frozen_calibration(camera_run / "calibrated-depth.json")
    secondary_cache = camera_run / "source-depth-secondary"
    _, secondary_fields = secondary_receipts(secondary_cache, camera_run / "secondary-depth.json", secondary)
    baseline_saved = torch.load(baseline_path, weights_only=True, map_location="cpu")
    model = NativeReader(len(baseline_saved["materials"])).eval()
    model.load_state_dict(baseline_saved["weights"])
    camera, saved = load_reader(camera_path)
    heads, head_settings = load_depth_heads(args.heads)
    verify_heads(head_settings, fit)
    result = {}
    for fold, entries, split, fields, read_field in (
        ("primary", primary, "train", primary_fields,
         lambda entry, rgb, field: read_development_depth(camera_run / "v1-full", entry, rgb, field)),
        ("secondary", secondary, "validation", secondary_fields,
         lambda entry, rgb, field: secondary_depth(secondary_cache, entry, rgb, field)),
    ):
        result[fold] = evaluate_fold(args.root, entries, split, archived["folds"][fold], fields, read_field,
                                     model, camera, saved, heads, head_settings, fit)
    return dict(
        scope="Same photographed owner groups on common valid v2-foreground patches for all four source depth arms.",
        vote_audit="Use native unfiltered anchor, rounding and archived per-arm translation. A true coordinate vote "
                   "must come from a patch of its photographed owner. Count it before collisions and winner selection.",
        grouping_oracle="Reference grouping replaces an owner's votes by componentwise median unrounded XYZ and "
                        "the strongest original owner-patch material and confidence. Keep the native unfiltered anchor, "
                        "rounding, translated origin, and strongest-winner collision rule. Unlabelled foreground "
                        "patches stay as original individual votes, although their survival in collisions can change. "
                        "This oracle requires reference labels to group patches.",
        artifact_sha256=archived["artifact_sha256"], prior_score_sha256=digest(args.scores),
        evaluator_sha256=digest(Path(__file__)), folds=result, elapsed_seconds=perf_counter() - start,
        device="cpu", torch=str(torch.__version__), numpy=np.__version__,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "camera-run", "scores", "heads", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    for name, default in (("primary", "development"), ("secondary", "secondary")):
        parser.add_argument("--" + name, type=Path, default=Path(f"datasets/camera-relative/{default}.json"))
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Use a fresh private receipt path")
    report = analyze(args)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
