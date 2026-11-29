"""Estimate a source-only fractional lattice phase on frozen camera-relative V1 depth votes."""

import argparse
from collections import Counter
from hashlib import sha256
from inspect import unwrap
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from evaluation.calibrated_depth_pilot import (BASELINE_SHA256, CAMERA_SHA256, V1_MODEL_SHA256, check_hash,
                                               invert, predicted_fields, score_build, substitute_depth)
from evaluation.calibrated_depth_support import CALIBRATION_SHA256, read_development_depth, read_frozen_calibration
from evaluation.camera_relative_pilot import DEVELOPMENT_SHA256, TRAIN_SHA256, cohort, common_checkpoint_settings
from evaluation.depth_prior_pilot import (SECONDARY_CACHE_SHA256, SECONDARY_RECEIPT_SHA256, fixed_score,
                                          report_placement, secondary_depth, secondary_receipts)
from evaluation.material_swap import fingerprint
from evaluation.secondary_depth_check import SECONDARY_SHA256
from evaluation.training_report import trace
from training.dataset import digest, frame
from unrenderer.camera_relative import build_from_centers, load_reader, patch_rays
from unrenderer.native import NativeReader


DEPTH_ARM = "v1_global_affine"
MIN_RESULTANT = 0.10
ALIGNMENT_TOLERANCE = 0.25


def estimate_phase(relative_centers, confidence):
    """Find the nearest equivalent phase along each world axis, abstaining when diffuse."""
    weights = np.asarray(confidence, dtype=np.float64)
    if relative_centers.shape != (len(weights), 3) or not (np.isfinite(weights) & (weights > 0)).all() or not len(weights):
        raise ValueError("Expected finite positive confidence on valid sampled centers")
    unit_angles = np.exp(2j * np.pi * (relative_centers - np.rint(relative_centers)))
    resultant = (weights @ unit_angles) / weights.sum()
    concentration = np.abs(resultant)
    phase = np.angle(resultant) / (2 * np.pi)
    phase = (phase + 0.5) % 1.0 - 0.5
    abstained = concentration < MIN_RESULTANT
    phase[abstained] = 0.0
    return phase, concentration, abstained


def quantized_build(relative_centers, phase, valid, ids, confidence, materials):
    """Apply phase before rounding, then use the exact existing collision resolver."""
    rounded = np.rint(relative_centers - phase)
    if np.any(rounded[confidence[valid].argmax()] != 0):
        raise ValueError("Lattice phase must preserve the strongest integer anchor")
    quantized_grid = np.full((*valid.shape, 3), np.nan)
    quantized_grid[valid] = rounded
    return build_from_centers(quantized_grid, ids, confidence, materials), rounded


def alignment(relative_centers, phase, weights):
    distance = np.abs(relative_centers - phase - np.rint(relative_centers - phase))
    aligned = distance <= ALIGNMENT_TOLERANCE
    return dict(per_axis_fraction=np.average(aligned, axis=0, weights=weights).tolist(),
                joint_fraction=float(np.average(aligned.all(1), weights=weights)))


def source_builds(centers, valid, ids, confidence, materials):
    decoder_mask = (ids > 0) & np.isfinite(confidence) & np.isfinite(centers).all(-1)
    if not np.array_equal(decoder_mask, valid):
        raise ValueError("Phase input changed the frozen valid patch mask")
    weights = confidence[valid]
    points = centers[valid]
    relative = points - points[weights.argmax()]
    phase, concentration, abstained = estimate_phase(relative, weights)
    original = build_from_centers(centers, ids, confidence, materials)
    zero = np.zeros(3)
    noop, original_positions = quantized_build(relative, zero, valid, ids, confidence, materials)
    if noop != original:
        raise ValueError("Zero phase must reproduce the original decoder byte-for-byte")
    candidate, new_positions = quantized_build(relative, phase, valid, ids, confidence, materials)
    source = dict(phase_blocks=phase.tolist(), resultant_strength=concentration.tolist(),
                  abstained_axes=abstained.tolist(), valid_patches=int(valid.sum()),
                  valid_patch_mask_sha256=sha256(valid.tobytes()).hexdigest(),
                  moved_vote_fraction=float(np.any(original_positions != new_positions, axis=1).mean()),
                  original_alignment=alignment(relative, zero, weights),
                  phase_alignment=alignment(relative, phase, weights),
                  original_build_sha256=fingerprint(original), phase_build_sha256=fingerprint(candidate))
    return original, candidate, source


def located_sets(build, owners, visible, truth, registration):
    traced = trace(build, owners, visible, registration)
    correct = traced.keys() & truth.keys()
    own = {point for point in correct if traced[point][0]}
    typed = {point for point in correct if traced[point][1] == truth[point]}
    return dict(correct=correct, own=own, correct_id=typed, own_id=own & typed, extras=traced.keys() - truth.keys(),
                source_winners={(tuple(block["xyz"]), tuple(block["evidence_xy"])) for block in build["blocks"]})


def preservation(original, changed):
    return {key: dict(kept=len(old & changed[key]), lost=len(old - changed[key]), gained=len(changed[key] - old))
            for key, old in original.items()}


def replay_fold(args, entries, split, archived, fields, load_field, model, reader, saved, fit):
    intrinsic = np.asarray(saved["intrinsic"])
    rays = patch_rays(saved["size"], intrinsic)
    rows, original_rows, changed_rows = [], [], []
    preserved = {}
    for entry in entries:
        name = entry["id"]
        source = args.root / "frames" / name / "rgb.png"
        raw = load_field(entry, source, fields[name])
        ids, confidence, _, depth, valid, ray, rotation = predicted_fields(source, model, reader, saved, rays)
        variants, _ = substitute_depth(raw, depth, valid, fit)
        centers = invert(ray, variants[DEPTH_ARM], rotation)
        original, candidate, audit = source_builds(centers, valid, ids, confidence, saved["materials"])

        # Source phase, abstentions, and winner patches are fixed before reference data enters.
        _, owners, visible = frame(args.root, entry, split)
        truth = {tuple(block["xyz_world"]): block["block_id"] for block in visible.values()}
        baseline = score_build(entry, original, owners, visible)
        registration = baseline["registration"]
        if {**baseline, "registration": list(registration)} != archived[DEPTH_ARM][name]:
            raise ValueError(f"Frozen global affine control did not replay: {name}")
        if fixed_score(entry, original, owners, visible, truth, registration) != baseline:
            raise ValueError(f"Fixed-translation scorer disagrees on the no-op arm: {name}")
        phased = fixed_score(entry, candidate, owners, visible, truth, registration)
        after = preservation(located_sets(original, owners, visible, truth, registration),
                             located_sets(candidate, owners, visible, truth, registration))
        for category, counts in after.items():
            preserved.setdefault(category, Counter()).update(counts)
        original_rows.append(baseline)
        changed_rows.append(phased)
        rows.append(dict(id=name, family=entry["family"], frame_sha256=entry["frame_sha256"],
                         depth_sha256=fields[name]["depth_sha256"], source=audit, preservation=after))
        print(f"Scored {name} at incumbent registration", flush=True)
    return dict(producer_split=split, frames=rows, preservation=preserved,
                arms=dict(strongest_patch=report_placement(original_rows),
                          circular_phase=report_placement(changed_rows)))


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
            raise ValueError("Expected mutually disjoint frozen training and development families")
        seen_families.update(families)
    fit, primary_archive, primary_fields = read_frozen_calibration(args.calibration)
    secondary_archive, secondary_fields = secondary_receipts(args.secondary_cache, args.secondary_control, secondary)
    baseline = torch.load(args.baseline, weights_only=True, map_location="cpu")
    reader, saved = load_reader(args.challenger)
    common_checkpoint_settings(baseline, saved, TRAIN_SHA256)
    model = NativeReader(len(saved["materials"])).eval()
    model.load_state_dict(baseline["weights"])

    def score_fold(entries, split, controls, fields, field_reader):
        return replay_fold(args, entries, split, controls, fields, field_reader, model, reader, saved, fit)

    result = dict(
        primary=score_fold(primary, "train", primary_archive, primary_fields,
                           lambda entry, rgb, field: read_development_depth(args.primary_cache, entry, rgb, field)),
        secondary=score_fold(secondary, "validation", secondary_archive, secondary_fields,
                             lambda entry, rgb, field: secondary_depth(args.secondary_cache, entry, rgb, field)),
    )
    return dict(
        scope="No-fit, source-only integer lattice phase on frozen globally calibrated V1 depth, fixed v4 rays "
              "and pose, and v2 foreground, materials, and confidence. Reference enters only after source decoding.",
        phase="Confidence-weighted circular mean per world axis of valid center positions relative to the incumbent "
              "strongest patch. Choose nearest equivalent phase and use zero shift on low-resultant axes.",
        registration="Freeze each image's incumbent position-only translation for both arms. Zero phase "
                     "reproduces the unfiltered archived controls exactly.",
        minimum_resultant=MIN_RESULTANT, source_alignment_tolerance_blocks=ALIGNMENT_TOLERANCE,
        artifact_sha256=dict(**hashes, calibration=CALIBRATION_SHA256, secondary_control=SECONDARY_RECEIPT_SHA256,
                             secondary_cache=SECONDARY_CACHE_SHA256, v1_depth_model=V1_MODEL_SHA256),
        code_sha256={name: digest(Path(unwrap(operation).__code__.co_filename)) for name, operation in {
            "evaluator": analyze, "decoder": build_from_centers, "frozen_maps": predicted_fields,
            "calibration": substitute_depth, "dataset": frame, "fixed_scorer": fixed_score}.items()},
        folds=result, elapsed_seconds=perf_counter() - start, torch=str(torch.__version__), numpy=np.__version__,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "train", "primary", "secondary", "baseline", "challenger", "calibration",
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
