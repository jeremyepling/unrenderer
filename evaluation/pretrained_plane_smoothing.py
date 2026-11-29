"""Test one-pass normal-projected depth smoothing through the frozen V1 affine decoder."""

import argparse
from collections import Counter, defaultdict
from inspect import unwrap
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
from PIL import Image
import torch

from evaluation.calibrated_depth_pilot import (
    BASELINE_SHA256, CAMERA_SHA256, check_hash, invert, predicted_fields, substitute_depth,
)
from evaluation.calibrated_depth_support import read_development_depth, read_frozen_calibration
from evaluation.camera_relative_pilot import DEVELOPMENT_SHA256, TRAIN_SHA256, cohort, common_checkpoint_settings
from evaluation.depth_prior_pilot import fixed_score, report_placement, secondary_depth, secondary_receipts
from evaluation.material_swap import fingerprint
from evaluation.pretrained_normal_audit import DEPTH_SHA256, NORMAL_SHA256, OFFSET, STRIDE, load_field, sampled_field
from evaluation.pretrained_plane_continuity import (
    ARMS as CONTINUITY_ARMS, NEIGHBOR_SLICES, private_field, receipt, same_plane_probability, source_pair_features,
)
from evaluation.secondary_depth_check import SECONDARY_SHA256
from evaluation.v1_hybrid_pilot import winner_support
from training.dataset import digest, frame
from unrenderer.camera_relative import build_from_centers, load_reader, patch_rays
from unrenderer.native import NativeReader


BASE = "v1_global_affine"
SOURCE_GATES = ("rgb_depth", "rgb_depth_normals")
ORACLE = "reference_plane_gate"
MINIMUM_ABS_DENOMINATOR = .2
MAX_DEPTH_ADJUSTMENT = .5
MINIMUM_VOTES = (4, 8)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def classifier_features(rgb, raw, normal):
    with Image.open(rgb) as image:
        color = np.asarray(image.convert("RGB"), dtype=np.float32)[OFFSET::STRIDE, OFFSET::STRIDE] / 255
    depth = np.asarray(raw, dtype=np.float32)
    span = float(np.quantile(depth, .95) - np.quantile(depth, .05))
    if normal.shape != color.shape or depth.shape != color.shape[:2] or span < 1e-8:
        raise ValueError(f"Unexpected continuity feature input on {rgb}")
    unit = normal / np.maximum(np.linalg.norm(normal, axis=-1, keepdims=True), 1e-8)
    return source_pair_features(color, depth / span, unit), unit


def gated_pairs(features, training, arm):
    head = training["heads"][arm]
    return [same_plane_probability(values, training, head) > head["threshold"] for values in features]


def smooth_depth(depth, rays, normals, valid, anchor, gates):
    """Project original neighbor samples to each recipient ray in one synchronous step."""
    forward = np.concatenate((rays, np.ones((*valid.shape, 1))), axis=-1)
    denominator = (normals * forward).sum(-1)
    alternatives = np.full((5, *valid.shape), np.nan)
    alternatives[0] = depth
    stats = Counter(accepted_foreground_pairs=0, usable_directed_projections=0)
    for pair_index, ((first, second), gate) in enumerate(zip(NEIGHBOR_SLICES, gates, strict=True)):
        allowed = gate & valid[first] & valid[second]
        stats["accepted_foreground_pairs"] += int(allowed.sum())
        for direction, (recipient, donor) in enumerate(((first, second), (second, first))):
            num = depth[donor] * (normals[recipient] * forward[donor]).sum(-1)
            den = denominator[recipient]
            usable = allowed & np.isfinite(num) & np.isfinite(den) & (np.abs(den) >= MINIMUM_ABS_DENOMINATOR)
            projected = np.divide(num, den, out=np.full_like(den, np.nan), where=usable)
            projected[~(np.isfinite(projected) & (projected > 0))] = np.nan
            alternatives[1 + 2 * pair_index + direction][recipient] = projected
            stats["usable_directed_projections"] += int(np.isfinite(projected).sum())
    participants = np.isfinite(alternatives[1:]).any(0)
    if anchor is not None:
        participants[anchor] = False
    smoothed = depth.copy()
    update = np.nanmedian(alternatives[:, participants], axis=0) - depth[participants]
    smoothed[participants] += np.clip(update, -MAX_DEPTH_ADJUSTMENT, MAX_DEPTH_ADJUSTMENT)
    delta = np.abs(smoothed[participants] - depth[participants])
    stats.update(patches_with_proposals=int(participants.sum()), changed_patches=int((delta > 1e-9).sum()),
                 clipped_patches=int((np.abs(update) > MAX_DEPTH_ADJUSTMENT).sum()))
    return smoothed, dict(stats, max_abs_adjustment_blocks=float(delta.max(initial=0)))


def reference_gates(owners, labels):
    sampled = owners[OFFSET::STRIDE, OFFSET::STRIDE]
    normals = np.zeros((int(owners.max()) + 1, 3), dtype=np.float64)
    offsets = np.zeros(len(normals))
    for face in labels["faces"]:
        index = face["id"]
        if 0 < index < len(normals):
            normals[index] = face["normal_world"]
            offsets[index] = normals[index] @ face["corners_world"][0]
    result = []
    for a, b in NEIGHBOR_SLICES:
        left, right = sampled[a], sampled[b]
        result.append((left > 0) & (right > 0) & (normals[left] == normals[right]).all(-1)
                      & np.isclose(offsets[left], offsets[right], atol=1e-7, rtol=0))
    return result


def primary_inputs(folder, entry, rgb, frozen, normal_receipt_sha):
    depth = read_development_depth(folder, entry, rgb, frozen)
    fields = folder / entry["id"] / "build" / "fields"
    receipt_path = fields / "receipt.json"
    check_hash(receipt_path, normal_receipt_sha)
    record = read(receipt_path)
    if record["model_sha256"] != dict(normal=NORMAL_SHA256, depth=DEPTH_SHA256):
        raise ValueError("The primary depth/normal producer changed")
    field = load_field(fields, record, "normal")
    with Image.open(rgb) as image:
        size = image.size
    normal = np.stack([sampled_field(field[..., axis], size) for axis in range(3)], axis=-1)
    return depth, normal, record["fields_sha256"]["normal"]


def secondary_inputs(depth_folder, normal_folder, entry, rgb, frozen, normal_row):
    depth = secondary_depth(depth_folder, entry, rgb, frozen)
    normal = private_field(normal_folder, normal_row, "normal", frozen["rgb_sha256"])
    return depth, normal, normal_row["normal_sha256"]


def anchored_geometry(depth, ray, rotation, valid, ids, confidence, materials):
    centers = invert(ray, depth, rotation)
    proposed_valid = (ids > 0) & np.isfinite(confidence) & np.isfinite(centers).all(-1)
    if not np.array_equal(proposed_valid, valid):
        raise ValueError("Smoothing changed the common V2 foreground support")
    build = build_from_centers(centers, ids, confidence, materials)
    support = winner_support(build, centers, ids, confidence)
    options = {"unfiltered": build}
    for minimum in MINIMUM_VOTES:
        options[f"min_support_{minimum}"] = dict(build, blocks=[
            block for block in build["blocks"] if support[block["xyz"]] >= minimum])
    return options


def photographed_groups(owners, visible, valid):
    sampled = owners[OFFSET::STRIDE, OFFSET::STRIDE]
    face_to_owner = np.zeros(int(owners.max()) + 1, dtype=np.int64)
    owner_blocks = {}
    for face, block in visible.items():
        face_to_owner[face] = block["id"]
        owner_blocks[block["id"]] = block
    identifiers = face_to_owner[sampled]
    locations = np.flatnonzero((identifiers > 0) & valid)
    sampled_ids = identifiers.ravel()[locations]
    order = np.argsort(sampled_ids, kind="stable")
    keys, starts = np.unique(sampled_ids[order], return_index=True)
    groups = [(owner_blocks[key], indices) for key, indices in
              zip(keys, np.split(locations[order], starts[1:]), strict=True)] if len(keys) else []
    return identifiers, groups


def vote_changes(before, after, valid, groups, registration):
    shift = np.asarray(registration)
    changed = (before != after).any(-1)
    overall = dict(valid_patches=int(valid.sum()), changed_rounded_patch_votes=int(changed[valid.ravel()].sum()))
    metrics = {kind: Counter() for kind in ("full_cube", "decorative")}
    for block, indices in groups:
        kind = "full_cube" if block["geometry_kind"] == "full_cube" else "decorative"
        counts = metrics[kind]
        expected = np.asarray(block["xyz_world"]) - shift
        original = bool((before[indices] == expected).all(-1).any())
        candidate = bool((after[indices] == expected).all(-1).any())
        counts.update(dict(owners=1, valid_owner_patches=len(indices),
                           changed_rounded_patch_votes=int(changed[indices].sum()),
                           owners_with_exact_xyz_before=int(original), owners_with_exact_xyz_after=int(candidate),
                           owners_gaining_exact_xyz=int(candidate and not original),
                           owners_losing_exact_xyz=int(original and not candidate)))
    return dict(**overall, owner_strata={kind: dict(counts) for kind, counts in metrics.items()})


def accepted_edge_owners(gates, valid, owner_ids):
    result = Counter()
    for (left, right), gate in zip(NEIGHBOR_SLICES, gates, strict=True):
        accepted = gate & valid[left] & valid[right]
        labeled = accepted & (owner_ids[left] > 0) & (owner_ids[right] > 0)
        same = labeled & (owner_ids[left] == owner_ids[right])
        result.update(dict(same_owner=int(same.sum()), cross_owner=int((labeled & ~same).sum()),
                           without_two_photographed_owners=int((accepted & ~labeled).sum())))
    return dict(result)


def summarize_trace(rows, arms):
    groups = {arm: defaultdict(Counter) for arm in arms}
    for row in rows:
        for arm, trace in row["vote_trace"].items():
            for key in ("valid_patches", "changed_rounded_patch_votes", "decoded_positions_gained",
                        "decoded_positions_lost"):
                groups[arm]["changes"][key] += trace[key]
            groups[arm]["accepted_edge_owners"].update(trace["accepted_edge_owners"])
            for kind, counts in trace["owner_strata"].items():
                groups[arm][kind].update(counts)
    return {arm: {key: dict(counts) for key, counts in group.items()} for arm, group in groups.items()}


def evaluate_fold(args, entries, split, load_inputs, fields, archived, training, baseline, camera, saved, fit):
    intrinsic = np.asarray(saved["intrinsic"])
    patch_base_rays = patch_rays(saved["size"], intrinsic)
    materials = saved["materials"]
    arms = (BASE, *SOURCE_GATES, ORACLE)
    score_rows = {arm: {} for arm in arms}
    source_rows = []
    for entry in entries:
        name = entry["id"]
        rgb = args.root / "frames" / name / "rgb.png"
        raw, raw_normal, normal_hash = load_inputs(entry, rgb, fields[name])
        features, normal = classifier_features(rgb, raw, raw_normal)
        ids, confidence, _, v4, valid, ray, rotation = predicted_fields(rgb, baseline, camera, saved, patch_base_rays)
        depth = substitute_depth(raw, v4, valid, fit)[0][BASE]
        anchor_index = np.flatnonzero(valid)[confidence[valid].argmax()]
        anchor = np.unravel_index(anchor_index, valid.shape)
        gates = {arm: gated_pairs(features, training, arm) for arm in SOURCE_GATES}
        source_deltas = {arm: smooth_depth(depth, ray, normal, valid, anchor, pair_gates)
                         for arm, pair_gates in gates.items()}
        depths = {BASE: depth, **{arm: changed for arm, (changed, _) in source_deltas.items()}}
        builds = {arm: anchored_geometry(field, ray, rotation, valid, ids, confidence, materials)
                  for arm, field in depths.items()}
        if any(field[anchor] != depth[anchor] for field in depths.values()):
            raise ValueError("Smoothing moved the original strongest-evidence anchor")

        # All source arms and vote thresholds are fixed before reference data enters.
        _, owners, visible = frame(args.root, entry, split)
        truth = {tuple(block["xyz_world"]): block["block_id"] for block in visible.values()}
        gates[ORACLE] = reference_gates(owners, read(rgb.parent / "labels.json"))
        oracle_depth, oracle_stats = smooth_depth(depth, ray, normal, valid, anchor, gates[ORACLE])
        builds[ORACLE] = anchored_geometry(oracle_depth, ray, rotation, valid, ids, confidence, materials)
        depths[ORACLE] = oracle_depth
        registration = archived[name]["registration"]
        owner_ids, groups = photographed_groups(owners, visible, valid)
        original_centers = invert(ray, depth, rotation)
        frozen_center = original_centers[anchor]
        original_votes = np.rint(original_centers - frozen_center).reshape(-1, 3)
        original_positions = {block["xyz"] for block in builds[BASE]["unfiltered"]["blocks"]}
        traces = {}
        for arm, pair_gates in gates.items():
            votes = np.rint(invert(ray, depths[arm], rotation) - frozen_center).reshape(-1, 3)
            adjusted_positions = {block["xyz"] for block in builds[arm]["unfiltered"]["blocks"]}
            traces[arm] = dict(**vote_changes(original_votes, votes, valid, groups, registration),
                               decoded_positions_gained=len(adjusted_positions - original_positions),
                               decoded_positions_lost=len(original_positions - adjusted_positions),
                               accepted_edge_owners=accepted_edge_owners(pair_gates, valid, owner_ids))
        rows = {}
        for arm, modes in builds.items():
            rows[arm] = {}
            for mode, build in modes.items():
                row = fixed_score(entry, build, owners, visible, truth, registration)
                if (arm, mode) == (BASE, "unfiltered") and row != archived[name]:
                    raise ValueError(f"Unchanged V1 affine control did not replay on {name}")
                score_rows[arm].setdefault(mode, []).append(row)
                rows[arm][mode] = fingerprint(build)
        source_rows.append(dict(id=name, family=entry["family"], anchor_xy=[int(anchor[1]), int(anchor[0])],
                                normal_sha256=normal_hash, depth_sha256=fields[name]["depth_sha256"],
                                unfiltered_baseline_control_matched=True, build_sha256=rows, vote_trace=traces,
                                adjustments={**{arm: stats for arm, (_, stats) in source_deltas.items()},
                                             ORACLE: oracle_stats}))
        print(f"{split} {name}: control matched, paired smoothing scored", flush=True)
    return dict(producer_split=split, frames=source_rows, vote_trace=summarize_trace(source_rows, (*SOURCE_GATES, ORACLE)),
                arms={arm: {mode: report_placement(rows) for mode, rows in groups.items()}
                      for arm, groups in score_rows.items()})


@torch.inference_mode()
def analyze(args):
    start = perf_counter()
    torch.set_num_threads(1)
    continuity = read(args.continuity)
    provenance = continuity["provenance"]
    for label, expected in (("train", TRAIN_SHA256), ("primary", DEVELOPMENT_SHA256), ("secondary", SECONDARY_SHA256)):
        if provenance[label] != expected:
            raise ValueError("Continuity classifier used a different frozen cohort")
    training = continuity["training"]
    if any(training["heads"][arm]["mask"] != list(CONTINUITY_ARMS[arm]) for arm in SOURCE_GATES):
        raise ValueError("Continuity heads do not match the requested feature ablation")
    check_hash(args.primary, DEVELOPMENT_SHA256)
    check_hash(args.secondary, SECONDARY_SHA256)
    primary, secondary = cohort(args.primary), cohort(args.secondary)
    run = args.camera_run
    fit, primary_archive, primary_fields = read_frozen_calibration(run / "calibrated-depth.json")
    normal_rows, normal_receipt_sha = receipt(args.secondary_normals, args.secondary, NORMAL_SHA256)
    if normal_receipt_sha != provenance["secondary_normal_receipt"]:
        raise ValueError("Secondary normals differ from the continuity control")
    depth_cache = run / "source-depth-secondary"
    secondary_archive, secondary_fields = secondary_receipts(depth_cache, run / "secondary-depth.json", secondary)
    check_hash(depth_cache / "receipt.json", provenance["secondary_depth_receipt"])
    baseline_path, camera_path = run / "baseline.pt", run / "camera.pt"
    check_hash(baseline_path, BASELINE_SHA256)
    check_hash(camera_path, CAMERA_SHA256)
    weights = torch.load(baseline_path, map_location="cpu", weights_only=True)
    baseline = NativeReader(len(weights["materials"])).eval()
    baseline.load_state_dict(weights["weights"])
    camera, saved = load_reader(camera_path)
    common_checkpoint_settings(weights, saved, TRAIN_SHA256)

    def primary_source(entry, rgb, field):
        return primary_inputs(run / "v1-full", entry, rgb, field, provenance[entry["id"]])

    def secondary_source(entry, rgb, field):
        return secondary_inputs(depth_cache, args.secondary_normals, entry, rgb, field, normal_rows[entry["id"]])

    folds = {}
    for name, entries, split, read_inputs, fields, archive in (
        ("primary", primary, "train", primary_source, primary_fields, primary_archive),
        ("secondary", secondary, "validation", secondary_source, secondary_fields, secondary_archive),
    ):
        folds[name] = evaluate_fold(args, entries, split, read_inputs, fields, archive[BASE], training,
                                    baseline, camera, saved, fit)
    source_hashes = {name: digest(Path(unwrap(operation).__code__.co_filename)) for name, operation in {
        "evaluator": analyze, "classifier": same_plane_probability, "source_fields": predicted_fields,
        "decoder": build_from_centers, "score": fixed_score}.items()}
    return dict(
        scope="No-fit adjacent-patch depth smoothing with identical MoGe projection for both source gate arms.",
        geometry="Each recipient uses its cached normal and the two unchanged V4 predicted block-center rays. "
                 "Project original neighboring V1 affine depth, aggregate the median of self and valid projections "
                 "once, clip the update, and retain the original strongest patch as the exact same anchor.",
        reference_diagnostic="The reference-plane arm replaces only the continuity gate with true visible plane "
                             "membership. It retains MoGe projection and changes no candidate eligibility or poses.",
        scoring="Score every arm and fixed support mode at the unfiltered V1 affine translation. "
                "Both source arms use saved training-only thresholds, and labels are accessed after prediction.",
        vote_trace="Compare rounded votes before winning-patch selection at the fixed original V1 anchor and "
                   "translation. An owner gains or loses an exact candidate only through its own patches. "
                   "Edge counts use the foreground acceptance mask before projection and separately count "
                   "edges without two photographed owners. Decorative coplanar surfaces can have different "
                   "face-to-center offsets.",
        cutoffs={arm: training["heads"][arm]["threshold"] for arm in SOURCE_GATES},
        max_depth_adjustment_blocks=MAX_DEPTH_ADJUSTMENT, min_abs_projection_denominator=MINIMUM_ABS_DENOMINATOR,
        minimum_votes=MINIMUM_VOTES, provenance=provenance, classifier_receipt_sha256=digest(args.continuity),
        calibration_sha256=digest(run / "calibrated-depth.json"), code_sha256=source_hashes,
        baseline_sha256=BASELINE_SHA256, camera_sha256=CAMERA_SHA256, folds=folds,
        device="cpu", torch=str(torch.__version__), numpy=np.__version__, elapsed_seconds=perf_counter() - start,
    )


def self_test():
    ray = np.array([[[0., 0.], [.2, 0.], [.4, 0.]]])
    normal = np.broadcast_to(np.array([1., 0., 1.]) / np.sqrt(2), (*ray.shape[:2], 3))
    on_plane = 10 / (ray[..., 0] + 1)
    depth = on_plane.copy()
    depth[0, 1] += .8
    valid = np.ones(depth.shape, dtype=bool)
    horizontal = np.ones((1, 2), dtype=bool)
    vertical = np.zeros((0, 3), dtype=bool)
    smoothed, stats = smooth_depth(depth, ray, normal, valid, (0, 0), (horizontal, vertical))
    np.testing.assert_allclose(smoothed[0, :2], [depth[0, 0], depth[0, 1] - .5])
    assert stats["clipped_patches"] >= 1 and stats["usable_directed_projections"] == 4
    np.testing.assert_array_equal(smooth_depth(depth, ray, normal, valid, (0, 0),
                                              (np.zeros_like(horizontal), vertical))[0], depth)
    missing = valid.copy()
    missing[0, 1] = False
    np.testing.assert_array_equal(smooth_depth(depth, ray, normal, missing, (0, 0), (horizontal, vertical))[0], depth)
    grazing = np.broadcast_to([0., 1., 0.], normal.shape)
    np.testing.assert_array_equal(smooth_depth(depth, ray, grazing, valid, (0, 0), (horizontal, vertical))[0], depth)
    points = np.array([[0, 0, 0], [1, 0, 0], [3, 0, 0]])
    moved = np.array([[0, 0, 0], [2, 0, 0], [1, 0, 0]])
    groups = [(dict(geometry_kind="full_cube", xyz_world=[11, 0, 0]), np.array([0, 1])),
              (dict(geometry_kind="decoration", xyz_world=[11, 0, 0]), np.array([2]))]
    trace = vote_changes(points, moved, valid, groups, (10, 0, 0))
    assert trace["changed_rounded_patch_votes"] == 2
    assert trace["owner_strata"]["full_cube"]["owners_losing_exact_xyz"] == 1
    assert trace["owner_strata"]["decorative"]["owners_gaining_exact_xyz"] == 1
    assert accepted_edge_owners((horizontal, vertical), valid, np.array([[1, 1, 2]])) == dict(
        same_owner=1, cross_owner=1, without_two_photographed_owners=0)


def main():
    if sys.argv[1:] == ["--self-test"]:
        self_test()
        print("Synthetic plane projection, clamping, fixed anchor, masked boundaries and grazing gates passed")
        return
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "continuity", "secondary-normals", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    for name, default in (("primary", "datasets/camera-relative/development.json"),
                          ("secondary", "datasets/camera-relative/secondary.json"),
                          ("camera-run", "runs/camera-pilot")):
        parser.add_argument("--" + name, type=Path, default=Path(default))
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Use a fresh private output path")
    result = analyze(args)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
