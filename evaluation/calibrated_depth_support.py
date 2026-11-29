"""Replay frozen calibrated depth with fixed XYZ vote thresholds and winner-patch material swaps."""

import argparse
from collections import Counter, defaultdict
from inspect import unwrap
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import __version__ as pillow_version
import torch

from evaluation.calibrated_depth_pilot import (BASELINE_SHA256, CAMERA_SHA256, V1_MODEL_SHA256, check_hash,
                                               load_depth, predicted_fields, read_camera, score_build,
                                               substitute_depth)
from evaluation.camera_geometry_oracles import invert
from evaluation.camera_relative_pilot import (ATLAS_RECEIPT, DEVELOPMENT_SHA256, TRAIN_SHA256, cohort,
                                              common_checkpoint_settings, material_report)
from evaluation.material_atlas_probe import Atlas, load_atlas
from evaluation.material_atlas_swap import CROP_SIZE, predict_materials
from evaluation.material_swap import fingerprint, typed_matches
from evaluation.position_support import MINIMUM_VOTES
from evaluation.score import score
from evaluation.training_report import trace
from training.camera_relative import SAMPLE_INDEX
from training.dataset import digest, frame
from unrenderer.camera_relative import (PATCH_SIZE, build_from_centers, load_reader, patch_rays, world_centers)
from unrenderer.native import NativeReader


CALIBRATION_SHA256 = "83df5b031a6940fbada27cf967ee63170b94f710977cdb665e1ca99d71981c33"
LEARNED = "learned_depth"
CALIBRATED = ("v1_global_affine", "v1_anchored_affine")
DEPTH_ARMS = (LEARNED, *CALIBRATED)
THRESHOLDS = (MINIMUM_VOTES["min-support-4"], MINIMUM_VOTES["min-support-8"])
DEPTH_GROUPS = ("all", "full_cube", "decorative")
NEAR_DEPTH_GAP = (0.5, 1.0)


def read_frozen_calibration(path):
    check_hash(path, CALIBRATION_SHA256)
    recipe = json.loads(path.read_text(encoding="utf-8"))
    expected = dict(train=TRAIN_SHA256, development=DEVELOPMENT_SHA256, baseline=BASELINE_SHA256,
                    challenger=CAMERA_SHA256, v1_depth_model=V1_MODEL_SHA256)
    if any(recipe["artifact_sha256"].get(name) != value for name, value in expected.items()):
        raise ValueError("Frozen calibration does not match this pilot's artifacts")
    controls = {arm: {row["id"]: row for row in recipe["arms"]["rgb_pose"][arm]["frames"]}
                for arm in DEPTH_ARMS}
    fields = {row["id"]: row for row in recipe["development_depth_diagnostics"]}
    return recipe["fit"], controls, fields


def support_filters(build, centers, ids, confidence):
    valid = (ids > 0) & np.isfinite(confidence) & np.isfinite(centers).all(axis=-1)
    candidates = centers[valid]
    counts = Counter()
    if len(candidates):
        anchor = candidates[confidence[valid].argmax()]
        rounded = np.rint(candidates - anchor).astype(np.int64)
        counts.update(map(tuple, rounded.tolist()))
    if counts.keys() != {tuple(block["xyz"]) for block in build["blocks"]}:
        raise ValueError("Support counting and camera decoder disagree on XYZ candidates")
    return {threshold: {**build, "blocks": [block for block in build["blocks"]
                                          if counts[tuple(block["xyz"])] >= threshold]}
            for threshold in THRESHOLDS}


def geometry_fingerprint(build):
    return fingerprint(sorted((tuple(block["xyz"]), *block["evidence_xy"]) for block in build["blocks"]))


def material_rows(entry, build, cached, owners, visible, catalog, registration):
    traced = trace(build, owners, visible, registration)
    points = list(traced)
    truth = {tuple(block["xyz_world"]): block["block_id"] for block in visible.values()}
    own = {point for point, (owned, _) in traced.items() if owned}
    patches = [tuple(block["evidence_xy"]) for block in build["blocks"]]
    alt_labels = [cached[patch]["atlas_closed"] for patch in patches]
    labels = [label for _, label in traced.values()]
    learned = typed_matches(labels, points, truth)
    atlas = typed_matches(alt_labels, points, truth)
    correct = len(truth.keys() & traced.keys())
    denominator = len(truth) + len(points)
    base = dict(id=entry["id"], family=entry["family"], registration=registration, correct=correct,
                missing=len(truth) - correct, extras=len(points) - correct, own=len(own),
                own_in_atlas_catalog=sum(truth[point] in catalog for point in own))
    baseline = dict(**base, correct_id=len(learned), own_id=len(learned & own),
                    position_id_f1=2 * len(learned) / denominator if denominator else 1)
    substitution = dict(**base, correct_id=len(atlas), own_id=len(atlas & own),
                        position_id_f1=2 * len(atlas) / denominator if denominator else 1,
                        changed_materials=sum(a != b for a, b in zip(labels, alt_labels, strict=True)),
                        correct_id_gained=len(atlas - learned), correct_id_lost=len(learned - atlas),
                        own_id_gained=len((atlas - learned) & own), own_id_lost=len((learned - atlas) & own))
    return {"learned": baseline, "atlas_closed": substitution}


def depth_metrics(errors):
    near = int((np.abs(errors) <= 0.5).sum())
    return dict(reference_winners=len(errors), within_half_block=near,
                within_half_block_fraction=near / len(errors) if len(errors) else None,
                median_absolute_error_blocks=float(np.median(np.abs(errors))) if len(errors) else None,
                median_signed_bias_blocks=float(np.median(errors)) if len(errors) else None)


def nearby_pair_order(owner_depth_rows):
    target = np.asarray([actual for actual, _ in owner_depth_rows])
    predicted = np.asarray([np.median(estimates) for _, estimates in owner_depth_rows])
    left, right = np.triu_indices(len(target), k=1)
    truth_gap = target[left] - target[right]
    prediction_gap = predicted[left] - predicted[right]
    near = (np.abs(truth_gap) >= NEAR_DEPTH_GAP[0]) & (np.abs(truth_gap) <= NEAR_DEPTH_GAP[1])
    return dict(pairs=int(near.sum()), correct=int((near & (truth_gap * prediction_gap > 0)).sum()),
                tied=int((near & (prediction_gap == 0)).sum()))


def winner_errors(build, depth, owners, visible, camera):
    sampled = owners[SAMPLE_INDEX::PATCH_SIZE, SAMPLE_INDEX::PATCH_SIZE]
    eye = np.asarray(camera["eye_world"])
    forward = np.asarray(camera["world_to_camera_rotation"])[2]
    errors = {group: [] for group in DEPTH_GROUPS}
    depths_by_owner = {}
    for block in build["blocks"]:
        x, y = block["evidence_xy"]
        owner = visible.get(int(sampled[y, x]))
        if owner is None:
            continue
        actual = (np.asarray(owner["xyz_world"]) + 0.5 - eye) @ forward
        prediction = depth[y, x]
        error = prediction - actual
        kind = "full_cube" if owner["geometry_kind"] == "full_cube" else "decorative"
        errors["all"].append(error)
        errors[kind].append(error)
        _, samples = depths_by_owner.setdefault(owner["id"], (actual, []))
        samples.append(prediction)
    return {group: np.asarray(values) for group, values in errors.items()}, nearby_pair_order(depths_by_owner.values())


def read_development_depth(cache, entry, rgb, frozen):
    fields = cache / entry["id"] / "build" / "fields"
    path = fields / "receipt.json"
    check_hash(path, frozen["depth_receipt_sha256"])
    receipt = json.loads(path.read_text(encoding="utf-8"))
    if (receipt["model_sha256"]["depth"], receipt["fields_sha256"]["depth"]) != (
            V1_MODEL_SHA256, frozen["depth_sha256"]):
        raise ValueError(f"Frozen development depth differs: {entry['id']}")
    check_hash(rgb, receipt["source_sha256"])
    return load_depth(fields / "depth.npz", frozen["depth_sha256"])


@torch.inference_mode()
def analyze(args):
    start = perf_counter()
    torch.set_num_threads(1)
    check_hash(args.development, DEVELOPMENT_SHA256)
    check_hash(args.baseline, BASELINE_SHA256)
    check_hash(args.challenger, CAMERA_SHA256)
    fit, controls, fields = read_frozen_calibration(args.calibration)
    entries = cohort(args.development)
    frame_ids = {entry["id"] for entry in entries}
    if len(entries) != 16 or fields.keys() != frame_ids or any(rows.keys() != frame_ids for rows in controls.values()):
        raise ValueError("Frozen calibration must cover all 16 development frames")

    baseline = torch.load(args.baseline, weights_only=True, map_location="cpu")
    reader, saved = load_reader(args.challenger)
    common_checkpoint_settings(baseline, saved, TRAIN_SHA256)
    vocabulary = baseline["materials"]
    model = NativeReader(len(vocabulary)).eval()
    model.load_state_dict(baseline["weights"])
    intrinsic = np.asarray(saved["intrinsic"])
    rays = patch_rays(saved["size"], intrinsic)

    atlas = load_atlas(args.atlas, frozenset(vocabulary))
    if atlas.receipt != ATLAS_RECEIPT:
        raise ValueError("Use the pinned Java 26.3 atlas from the original winner-patch test")
    atlas = Atlas(atlas.descriptors, atlas.templates, {"atlas_closed": atlas.catalogs["atlas_closed"]}, atlas.receipt)
    catalog = atlas.support["atlas_closed"]
    if not catalog:
        raise ValueError("The atlas has no materials in the shared training vocabulary")

    result_rows = defaultdict(list)
    geometry = defaultdict(list)
    calibration_errors = {arm: defaultdict(list) for arm in DEPTH_ARMS}
    depth_frames = defaultdict(list)
    crops = []
    for entry in entries:
        name = entry["id"]
        rgb = args.root / "frames" / name / "rgb.png"
        raw = read_development_depth(args.development_cache, entry, rgb, fields[name])
        ids, confidence, votes, depth, valid, ray, rotation = predicted_fields(rgb, model, reader, saved, rays)
        depths, _ = substitute_depth(raw, depth, valid, fit)
        builds = {}
        parents = {}
        minimum = {}
        for arm in DEPTH_ARMS:
            centers = (world_centers(votes, intrinsic, rotation) if arm == LEARNED
                       else invert(ray, depths[arm], rotation))
            build = build_from_centers(centers, ids, confidence, vocabulary)
            builds[arm] = build
            parents[arm] = arm
            minimum[arm] = 1
            if arm in CALIBRATED:
                for threshold, kept in support_filters(build, centers, ids, confidence).items():
                    key = f"{arm}_support_{threshold}"
                    builds[key] = kept
                    parents[key] = arm
                    minimum[key] = threshold

        # Crop and geometry decisions depend on screenshot data only.
        digests = {arm: geometry_fingerprint(build) for arm, build in builds.items()}
        cached = predict_materials(rgb, atlas, builds)
        crops.append(dict(id=name, unique_crops=len(cached), depth_sha256=fields[name]["depth_sha256"],
                          depth_receipt_sha256=fields[name]["depth_receipt_sha256"]))
        _, owners, visible = frame(args.root, entry, "train")
        camera = read_camera(rgb)
        fitted = {}
        for arm, build in builds.items():
            row = score_build(entry, build, owners, visible)
            fitted[arm] = row["registration"]
            if arm in DEPTH_ARMS:
                if {**row, "registration": list(row["registration"])} != controls[arm][name]:
                    raise ValueError(f"Frozen RGB unfiltered control did not replay: {arm} {name}")
                errors, pairs = winner_errors(build, depths[arm], owners, visible, camera)
                for group, values in errors.items():
                    calibration_errors[arm][group].append(values)
                depth_frames[arm].append(dict(id=name, family=entry["family"], winners=len(build["blocks"]),
                                              groups={key: depth_metrics(values) for key, values in errors.items()},
                                              near_depth_pair_order=pairs))
            alignment = {"fitted_translation": fitted[arm]}
            if parents[arm] != arm:
                alignment["frozen_unfiltered_translation"] = fitted[parents[arm]]
            for registration_name, registration in alignment.items():
                material = material_rows(entry, build, cached, owners, visible, catalog, registration)
                if registration_name == "fitted_translation" and any(
                        material["learned"][key] != value for key, value in row.items()):
                    raise ValueError(f"Material scorer disagreed with the common scorer: {arm} {name}")
                for material_arm, material_row in material.items():
                    result_rows[arm, registration_name, material_arm].append(material_row)
            if geometry_fingerprint(build) != digests[arm]:
                raise ValueError(f"Material scoring changed positions or winner patches: {arm} {name}")
            geometry[arm].append(dict(id=name, family=entry["family"], parent=parents[arm],
                                      minimum_votes=minimum[arm], winners=len(build["blocks"]),
                                      relative_xyz_and_winner_sha256=digests[arm], translations=alignment))
        print(f"Scored {name}", flush=True)

    families = sorted({entry["family"] for entry in entries})
    arms = defaultdict(dict)
    for (arm, registration_name, material_arm), rows in result_rows.items():
        arms[arm].setdefault(registration_name, {})[material_arm] = material_report(rows, families)
    winner_depth = {}
    for arm, groups in calibration_errors.items():
        pair_totals = Counter()
        for depth_row in depth_frames[arm]:
            pair_totals.update(depth_row["near_depth_pair_order"])
        winner_depth[arm] = dict(groups={group: depth_metrics(np.concatenate(values)) for group, values in groups.items()},
                                 near_depth_pair_order=dict(pair_totals), frames=depth_frames[arm])
    return dict(
        artifact_sha256=dict(calibration=CALIBRATION_SHA256, train=TRAIN_SHA256, development=DEVELOPMENT_SHA256,
                             baseline=BASELINE_SHA256, challenger=CAMERA_SHA256, v1_depth_model=V1_MODEL_SHA256),
        code_sha256={name: digest(Path(unwrap(operation).__code__.co_filename)) for name, operation in {
            "evaluator": analyze, "calibration": substitute_depth, "back_projection": invert,
            "camera_reader": predicted_fields, "camera_decoder": build_from_centers, "scorer": score,
            "ownership": trace, "dataset": frame, "atlas_matcher": load_atlas, "atlas_crop": predict_materials}.items()},
        scope="RGB rotation only. Replay frozen calibration without fitting. Development producer split train.",
        minimum_votes=THRESHOLDS,
        registration="One position-only translation per frame and arm. Also score each filter at the parent "
                     "unfiltered build's translation. Both material policies use the same translation and evidence.",
        depth_diagnostic="At unfiltered output winner patches with a known photographed owner, compare the "
                         "predicted forward depth with the labelled owner center's true forward depth. "
                         "Positive bias is too far. Near pairs use one median prediction per distinct photographed "
                         "owner in the same frame and an absolute true forward-depth gap of 0.5 to 1 block.",
        near_depth_pair_gap_blocks=NEAR_DEPTH_GAP,
        atlas=atlas.receipt, atlas_catalog_size=len(catalog), common_vocabulary_size=len(vocabulary),
        atlas_crop_native_pixels=CROP_SIZE, crops=crops,
        arms={arm: dict(geometry=geometry[arm], scores=scores) for arm, scores in arms.items()},
        unfiltered_winner_depth=winner_depth, elapsed_seconds=perf_counter() - start,
        torch=str(torch.__version__), numpy=np.__version__, pillow=pillow_version,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "development", "baseline", "challenger", "development-cache", "calibration", "atlas", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Use a fresh output path")
    result = analyze(args)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as output:
        json.dump(result, output, indent=2, allow_nan=False)
        output.write("\n")


if __name__ == "__main__":
    main()
