"""Measure reference-chooser headroom among 27 fixed fractional lattice offsets."""

import argparse
from collections import Counter
from inspect import unwrap
from itertools import product
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import torch

from evaluation.calibrated_depth_pilot import (
    BASELINE_SHA256, CAMERA_SHA256, check_hash, invert, predicted_fields, substitute_depth,
)
from evaluation.calibrated_depth_support import read_development_depth, read_frozen_calibration
from evaluation.camera_relative_pilot import DEVELOPMENT_SHA256, TRAIN_SHA256, cohort, common_checkpoint_settings
from evaluation.depth_prior_pilot import fixed_score, report_placement, secondary_depth, secondary_receipts
from evaluation.material_swap import fingerprint
from evaluation.pretrained_lattice_phase import DEPTH_ARM, located_sets, preservation, quantized_build
from evaluation.secondary_depth_check import SECONDARY_SHA256
from evaluation.training_report import summarize
from training.dataset import digest, frame
from unrenderer.camera_relative import build_from_centers, load_reader, patch_rays
from unrenderer.native import NativeReader


ZERO = (0, 0, 0)
CHOICE_FIELDS = ("own_id", "own", "correct_id", "correct")
OFFSETS_IN_THIRDS = (ZERO, *(point for point in product((-1, 0, 1), repeat=3) if point != ZERO))


def rank(score):
    return tuple(score[field] for field in CHOICE_FIELDS) + (-score["extras"],)


def choose(rows):
    # Candidate order keeps zero on a tie, then resolves other ties lexicographically.
    return max(range(len(rows)), key=lambda index: rank(rows[index]))


def evaluate_fold(args, entries, split, controls, fields, read_field, model, reader, saved, fit, prior):
    intrinsic = np.asarray(saved["intrinsic"])
    rays = patch_rays(saved["size"], intrinsic)
    incumbent_rows, winner_rows, frames = [], [], []
    by_offset = [[] for _ in OFFSETS_IN_THIRDS]
    winner_counts = Counter()
    paired = {}
    for entry in entries:
        name = entry["id"]
        rgb = args.root / "frames" / name / "rgb.png"
        raw = read_field(entry, rgb, fields[name])
        ids, confidence, _, depth, valid, ray, rotation = predicted_fields(rgb, model, reader, saved, rays)
        affine = substitute_depth(raw, depth, valid, fit)[0][DEPTH_ARM]
        centers = invert(ray, affine, rotation)
        if not np.array_equal(valid, (ids > 0) & np.isfinite(confidence) & np.isfinite(centers).all(-1)):
            raise ValueError(f"Affine geometry changed the shared foreground on {name}")
        valid_centers = centers[valid]
        anchor_index = confidence[valid].argmax()
        relative = valid_centers - valid_centers[anchor_index]
        original = build_from_centers(centers, ids, confidence, saved["materials"])
        no_op, original_votes = quantized_build(relative, np.zeros(3), valid, ids, confidence, saved["materials"])
        original_sha = fingerprint(original)
        if original != no_op or original_sha != prior[name]["source"]["original_build_sha256"]:
            raise ValueError(f"Zero offset did not reproduce the archived V1 build on {name}")

        # No scene labels affect the defined offset candidates, projection, or collision handling.
        _, owners, visible = frame(args.root, entry, split)
        truth = {tuple(block["xyz_world"]): block["block_id"] for block in visible.values()}
        registration = controls[DEPTH_ARM][name]["registration"]
        incumbent = fixed_score(entry, no_op, owners, visible, truth, registration)
        if incumbent != controls[DEPTH_ARM][name]:
            raise ValueError(f"Original score did not replay at frozen registration: {name}")
        evaluated, selected_build = [incumbent], no_op
        moved = [0]
        best = 0
        for index, thirds in enumerate(OFFSETS_IN_THIRDS[1:], start=1):
            candidate, rounded = quantized_build(relative, np.asarray(thirds) / 3, valid, ids, confidence,
                                                 saved["materials"])
            row = fixed_score(entry, candidate, owners, visible, truth, registration)
            evaluated.append(row)
            moved.append(int((original_votes != rounded).any(-1).sum()))
            if rank(row) > rank(evaluated[best]):
                best, selected_build = index, candidate
        if best != choose(evaluated):
            raise ValueError("Tie-breaking disagrees with the declared reference chooser")
        for group, row in zip(by_offset, evaluated, strict=True):
            group.append(row)
        incumbent_rows.append(incumbent)
        winner_rows.append(evaluated[best])
        winner_counts[best] += 1
        before = located_sets(no_op, owners, visible, truth, registration)
        after = located_sets(selected_build, owners, visible, truth, registration)
        changes = preservation(before, after)
        for field, values in changes.items():
            paired.setdefault(field, Counter()).update(values)
        frames.append(dict(
            id=name, family=entry["family"], frame_sha256=entry["frame_sha256"],
            original_build_sha256=original_sha, selected_build_sha256=fingerprint(selected_build),
            depth_sha256=fields[name]["depth_sha256"], no_op_matched=True, registration=registration,
            valid_patches=int(valid.sum()), chosen_offset_thirds=OFFSETS_IN_THIRDS[best], preservation=changes,
            candidates=[dict(offset_thirds=thirds, moved_patch_votes=count,
                             **{key: row[key] for key in (*CHOICE_FIELDS, "extras", "missing", "position_id_f1")})
                        for thirds, count, row in zip(OFFSETS_IN_THIRDS, moved, evaluated, strict=True)],
        ))
        print(f"{split} {name}: zero matched; evaluated {len(evaluated)} fixed offsets", flush=True)
    return dict(
        producer_split=split, frames=frames, paired_preservation=paired,
        arms=dict(incumbent=report_placement(incumbent_rows), reference_chooser=report_placement(winner_rows)),
        offsets=[dict(offset_thirds=thirds, chosen_images=winner_counts[index], **summarize(by_offset[index]))
                 for index, thirds in enumerate(OFFSETS_IN_THIRDS)],
    )


@torch.inference_mode()
def analyze(args):
    start = perf_counter()
    torch.set_num_threads(1)
    run = args.camera_run
    check_hash(args.primary, DEVELOPMENT_SHA256)
    check_hash(args.secondary, SECONDARY_SHA256)
    check_hash(run / "baseline.pt", BASELINE_SHA256)
    check_hash(run / "camera.pt", CAMERA_SHA256)
    primary, secondary = cohort(args.primary), cohort(args.secondary)
    with args.phase_receipt.open(encoding="utf-8") as stream:
        phase = json.load(stream)
    for key, value in dict(primary=DEVELOPMENT_SHA256, secondary=SECONDARY_SHA256, baseline=BASELINE_SHA256,
                           challenger=CAMERA_SHA256).items():
        if phase["artifact_sha256"][key] != value:
            raise ValueError(f"The original lattice replay used a different {key} artifact")
    fit, primary_controls, primary_fields = read_frozen_calibration(run / "calibrated-depth.json")
    depth_cache = run / "source-depth-secondary"
    secondary_controls, secondary_fields = secondary_receipts(depth_cache, run / "secondary-depth.json", secondary)
    weights = torch.load(run / "baseline.pt", map_location="cpu", weights_only=True)
    model = NativeReader(len(weights["materials"])).eval()
    model.load_state_dict(weights["weights"])
    reader, saved = load_reader(run / "camera.pt")
    common_checkpoint_settings(weights, saved, TRAIN_SHA256)

    def score(entries, split, fold, controls, fields, read_field):
        prior = {row["id"]: row for row in phase["folds"][fold]["frames"]}
        return evaluate_fold(args, entries, split, controls, fields, read_field, model, reader, saved, fit, prior)

    return dict(
        scope="Reference-assisted, image-level chooser over a fixed cube of global fractional voxel offsets.",
        offset_rule="Subtract each predeclared offset from the same unrounded relative centers before rounding. "
                    "No new rays, foreground, material scores, poses, or depth estimates. The original strongest "
                    "patch still rounds to the zero anchor for every option.",
        registration="Each arm uses the original V1 affine fitted translation, with no alternative registration search.",
        objective="Maximize photographed own+ID, then own position, typed positions, positions, and fewer extras. "
                  "The incumbent wins exact ties. The chooser uses reference labels and supplies a diagnostic ceiling "
                  "for these 27 choices only.",
        offset_unit_blocks=1 / 3, offsets_in_thirds=OFFSETS_IN_THIRDS,
        artifact_sha256={**phase["artifact_sha256"], "phase_receipt": digest(args.phase_receipt)},
        code_sha256={key: digest(Path(unwrap(function).__code__.co_filename)) for key, function in dict(
            evaluator=analyze, quantization=quantized_build, score=fixed_score, decode=build_from_centers).items()},
        folds=dict(
            primary=score(primary, "train", "primary", primary_controls, primary_fields,
                          lambda entry, rgb, field: read_development_depth(run / "v1-full", entry, rgb, field)),
            secondary=score(secondary, "validation", "secondary", secondary_controls, secondary_fields,
                            lambda entry, rgb, field: secondary_depth(depth_cache, entry, rgb, field)),
        ),
        elapsed_seconds=perf_counter() - start, device="cpu", torch=str(torch.__version__), numpy=np.__version__,
    )


def self_test():
    valid = np.ones((1, 4), dtype=bool)
    ids = np.array([[1, 2, 2, 1]])
    confidence = np.array([[.9, .5, .8, .7]])
    relative = np.array([[0., 0., 0.], [.3, 0., 0.], [.9, 0., 0.], [1.45, 0., 0.]])
    materials = ["stone", "bricks"]
    original = build_from_centers(relative.reshape((1, 4, 3)), ids, confidence, materials)
    no_op, _ = quantized_build(relative, np.zeros(3), valid, ids, confidence, materials)
    assert no_op == original
    assert len(OFFSETS_IN_THIRDS) == len(set(OFFSETS_IN_THIRDS)) == 27
    for thirds in OFFSETS_IN_THIRDS:
        _, points = quantized_build(relative, np.asarray(thirds) / 3, valid, ids, confidence, materials)
        np.testing.assert_array_equal(points[0], ZERO)
    candidate, points = quantized_build(relative, np.asarray((-1, 0, 0)) / 3, valid, ids, confidence, materials)
    assert len(candidate["blocks"]) == 3 and candidate["blocks"][1]["evidence_xy"] == [2, 0]
    fake = dict(own_id=2, own=3, correct_id=3, correct=5, extras=9)
    assert choose([fake, fake, dict(fake, extras=10)]) == 0
    assert choose([fake, dict(fake, own_id=3, extras=20)]) == 1


def main():
    if sys.argv[1:] == ["--self-test"]:
        self_test()
        print("Fixed offset cube, exact zero replay, anchor, collisions and chooser ties passed")
        return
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
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
