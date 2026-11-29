"""Rank frozen lattice phases by native source patch ray intersection with their voted cubes."""

import argparse
from collections import Counter
from inspect import unwrap
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from evaluation.calibrated_depth_pilot import (BASELINE_SHA256, CAMERA_SHA256, check_hash, invert,
                                               predicted_fields, score_build, substitute_depth)
from evaluation.calibrated_depth_support import read_development_depth, read_frozen_calibration
from evaluation.camera_relative_pilot import DEVELOPMENT_SHA256, TRAIN_SHA256, cohort, common_checkpoint_settings
from evaluation.depth_prior_pilot import fixed_score, report_placement, secondary_depth, secondary_receipts
from evaluation.material_swap import fingerprint
from evaluation.pretrained_lattice_headroom import OFFSETS_IN_THIRDS
from evaluation.pretrained_lattice_phase import DEPTH_ARM, located_sets, preservation, quantized_build
from evaluation.secondary_depth_check import SECONDARY_SHA256
from training.dataset import digest, frame
from unrenderer.camera_relative import build_from_centers, load_reader, patch_rays
from unrenderer.native import NativeReader


PHASE_RECEIPT_SHA256 = "c154874f8096e2fcaf933abaa87af9bcedeff804a728ca55e5deaffa62ca6e9b"
MIN_SUPPORT_GAIN = 0.002
PARALLEL_EPSILON = 1e-12


def ray_slabs(directions):
    """Precompute intervals for world rays originating at the camera (0,0,0)."""
    directions = np.asarray(directions, dtype=np.float64)
    parallel = np.abs(directions) <= PARALLEL_EPSILON
    reciprocal = np.divide(1.0, directions, out=np.zeros_like(directions), where=~parallel)
    return parallel, reciprocal, 0.5 * np.sign(directions)


def ray_cube_hits(centers, slabs):
    """Test closed unit boxes about corresponding centers for a common ray t >= 0."""
    parallel, reciprocal, signed_half = slabs
    outside_parallel = np.any(parallel & (np.abs(centers) > 0.5), axis=1)
    near = np.where(parallel, -np.inf, (centers - signed_half) * reciprocal).max(axis=1)
    far = np.where(parallel, np.inf, (centers + signed_half) * reciprocal).min(axis=1)
    return ~outside_parallel & (far >= np.maximum(near, 0.0))


def choose_candidate(fractions):
    best = max(range(len(fractions)), key=fractions.__getitem__)
    return best if fractions[best] - fractions[0] >= MIN_SUPPORT_GAIN else 0


def source_candidates(centers, directions, valid, ids, confidence, materials):
    decoder_mask = (ids > 0) & np.isfinite(confidence) & np.isfinite(centers).all(-1)
    if (not np.array_equal(decoder_mask, valid) or directions.shape != (int(valid.sum()), 3)
            or not np.isfinite(directions).all()):
        raise ValueError("Source rays or frozen foreground mask differ")
    weights = confidence[valid].astype(np.float64)
    if not len(weights) or not (weights > 0).all():
        raise ValueError("Expected positive confidence on nonempty frozen foreground")
    world = centers[valid]
    origin = world[weights.argmax()]
    relative = world - origin
    slabs = ray_slabs(directions)
    weight_total = weights.sum()
    scores, hits_per_candidate = [], []
    for thirds in OFFSETS_IN_THIRDS:
        phase = np.asarray(thirds) / 3
        discrete = np.rint(relative - phase)
        physical_cubes = origin + phase + discrete
        hits = ray_cube_hits(physical_cubes, slabs)
        scores.append(float(weights[hits].sum() / weight_total))
        hits_per_candidate.append(int(hits.sum()))
    best = choose_candidate(scores)
    no_op, original_votes = quantized_build(relative, np.zeros(3), valid, ids, confidence, materials)
    if no_op != build_from_centers(centers, ids, confidence, materials):
        raise ValueError("Zero phase did not reproduce the exact incumbent decoder")
    chosen, chosen_votes = (no_op, original_votes) if best == 0 else quantized_build(
        relative, np.asarray(OFFSETS_IN_THIRDS[best]) / 3, valid, ids, confidence, materials)
    return no_op, chosen, dict(
        chosen_offset_thirds=OFFSETS_IN_THIRDS[best], valid_patches=len(weights),
        moved_patch_votes=int(np.any(original_votes != chosen_votes, axis=1).sum()),
        source_support_gain=scores[best] - scores[0],
        candidates=[dict(offset_thirds=thirds, hit_patches=count, weighted_hit_fraction=score)
                    for thirds, count, score in zip(OFFSETS_IN_THIRDS, hits_per_candidate, scores, strict=True)],
    )


def replay_fold(args, entries, split, controls, fields, load_field, model, reader, saved, fit, prior):
    patch_base_rays = patch_rays(saved["size"], np.asarray(saved["intrinsic"]))
    rows, incumbent_rows, selected_rows, translated_rows = [], [], [], []
    preserved = {}
    owner_kind_preserved = {"full_cube": Counter(), "decorative": Counter()}
    offsets = Counter()
    for entry in entries:
        name = entry["id"]
        rgb = args.root / "frames" / name / "rgb.png"
        raw = load_field(entry, rgb, fields[name])
        ids, confidence, _, depth, valid, ray, rotation = predicted_fields(rgb, model, reader, saved, patch_base_rays)
        affine = substitute_depth(raw, depth, valid, fit)[0][DEPTH_ARM]
        centers = invert(ray, affine, rotation)
        base_directions = np.column_stack((patch_base_rays[valid], np.ones(int(valid.sum())))) @ rotation
        incumbent, selected, source = source_candidates(centers, base_directions, valid, ids, confidence, saved["materials"])
        incumbent_sha = fingerprint(incumbent)
        if incumbent_sha != prior[name]["source"]["original_build_sha256"]:
            raise ValueError(f"Zero-phase build differs from frozen archive: {name}")

        # The source selector has finished before any reference labels or site registration enter scoring.
        _, owners, visible = frame(args.root, entry, split)
        truth = {tuple(block["xyz_world"]): block["block_id"] for block in visible.values()}
        registration = controls[DEPTH_ARM][name]["registration"]
        original = fixed_score(entry, incumbent, owners, visible, truth, registration)
        if original != controls[DEPTH_ARM][name]:
            raise ValueError(f"Zero-phase score differs from the frozen archive: {name}")
        winner = fixed_score(entry, selected, owners, visible, truth, registration)
        before = located_sets(incumbent, owners, visible, truth, registration)
        after = located_sets(selected, owners, visible, truth, registration)
        paired = preservation(before, after)
        cube_positions = {tuple(block["xyz_world"]) for block in visible.values()
                          if block["geometry_kind"] == "full_cube"}
        kinds = {"full_cube": cube_positions, "decorative": truth.keys() - cube_positions}
        paired_kinds = {kind: preservation({"own_id": before["own_id"] & cells},
                                           {"own_id": after["own_id"] & cells})["own_id"]
                        for kind, cells in kinds.items()}
        for kind, counts in paired_kinds.items():
            owner_kind_preserved[kind].update(counts)
        for metric, counts in paired.items():
            preserved.setdefault(metric, Counter()).update(counts)
        offsets[source["chosen_offset_thirds"]] += 1
        incumbent_rows.append(original)
        selected_rows.append(winner)
        translated_rows.append(original if selected is incumbent else score_build(entry, selected, owners, visible))
        rows.append(dict(id=name, family=entry["family"], frame_sha256=entry["frame_sha256"],
                         depth_sha256=fields[name]["depth_sha256"], incumbent_build_sha256=incumbent_sha,
                         selected_build_sha256=fingerprint(selected), registration=registration,
                         preservation=paired, exact_id_preservation_by_owner_kind=paired_kinds, **source))
        print(f"Scored {name} at frozen registration, source phase {source['chosen_offset_thirds']}", flush=True)
    return dict(producer_split=split, frames=rows, preservation=preserved,
                exact_id_preservation_by_owner_kind=owner_kind_preserved,
                chosen_offsets=[dict(offset_thirds=thirds, frames=offsets[thirds]) for thirds in OFFSETS_IN_THIRDS],
                arms=dict(incumbent=report_placement(incumbent_rows), ray_support=report_placement(selected_rows)),
                ordinary_translation=dict(incumbent=report_placement(incumbent_rows),
                                          ray_support=report_placement(translated_rows)))


@torch.inference_mode()
def analyze(args):
    start = perf_counter()
    torch.set_num_threads(1)
    run = args.camera_run
    hashes = {name: check_hash(path, expected) for name, path, expected in (
        ("primary", args.primary, DEVELOPMENT_SHA256), ("secondary", args.secondary, SECONDARY_SHA256),
        ("baseline", run / "baseline.pt", BASELINE_SHA256), ("challenger", run / "camera.pt", CAMERA_SHA256),
        ("phase_receipt", args.phase_receipt, PHASE_RECEIPT_SHA256))}
    primary, secondary = map(cohort, (args.primary, args.secondary))
    if (len(primary), len(secondary)) != (16, 16) or {entry["family"] for entry in primary} & {
            entry["family"] for entry in secondary}:
        raise ValueError("Expected both disjoint 16-frame development folds")
    prior = json.loads(args.phase_receipt.read_text(encoding="utf-8"))
    fit, primary_controls, primary_fields = read_frozen_calibration(run / "calibrated-depth.json")
    depth_cache = run / "source-depth-secondary"
    secondary_controls, secondary_fields = secondary_receipts(depth_cache, run / "secondary-depth.json", secondary)
    baseline = torch.load(run / "baseline.pt", weights_only=True, map_location="cpu")
    reader, saved = load_reader(run / "camera.pt")
    common_checkpoint_settings(baseline, saved, TRAIN_SHA256)
    model = NativeReader(len(saved["materials"])).eval()
    model.load_state_dict(baseline["weights"])

    def score_fold(entries, split, fold, controls, fields, load_field):
        archived = {row["id"]: row for row in prior["folds"][fold]["frames"]}
        return replay_fold(args, entries, split, controls, fields, load_field, model, reader, saved, fit, archived)

    return dict(
        scope="No-fit source chooser among the same 27 frozen phases. One choice per image. Reference labels "
              "enter after phase and voxel winners are fixed, only to score placement.",
        ray_rule="Project each actual native patch ray with fixed training K and the same RGB-estimated rotation. "
                 "Test t>=0 against the closed world-axis unit cube at strongest center + phase + rounded vote. "
                 "Use the baseline confidence-weighted hit fraction over all valid foreground patches.",
        choice_rule="Largest weighted hit fraction. Zero wins an exact tie and any gain below the fixed threshold. "
                    "Resolve other ties in the previously declared offset order.",
        registration="Paired preservation and primary scores use the archived V1 affine translation. The ordinary "
                     "comparison also refits one position-only translation per arm. All source choices are fixed first.",
        minimum_support_gain=MIN_SUPPORT_GAIN, parallel_direction_epsilon=PARALLEL_EPSILON,
        artifact_sha256={**prior["artifact_sha256"], **hashes},
        code_sha256={name: digest(Path(unwrap(operation).__code__.co_filename)) for name, operation in {
            "evaluator": analyze, "decoder": build_from_centers, "candidate_offsets": source_candidates,
            "quantizer": quantized_build, "source_rays": patch_rays, "fixed_scorer": fixed_score}.items()},
        folds=dict(
            primary=score_fold(primary, "train", "primary", primary_controls, primary_fields,
                               lambda entry, rgb, field: read_development_depth(run / "v1-full", entry, rgb, field)),
            secondary=score_fold(secondary, "validation", "secondary", secondary_controls, secondary_fields,
                                 lambda entry, rgb, field: secondary_depth(depth_cache, entry, rgb, field))),
        elapsed_seconds=perf_counter() - start, torch=str(torch.__version__), numpy=np.__version__, device="cpu",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "phase-receipt", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    for name, default in (("camera-run", "runs/camera-pilot"), ("primary", "datasets/camera-relative/development.json"),
                          ("secondary", "datasets/camera-relative/secondary.json")):
        parser.add_argument("--" + name, type=Path, default=Path(default))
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
