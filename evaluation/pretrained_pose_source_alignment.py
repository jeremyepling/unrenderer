"""Reconcile refined and original camera gauges using same-patch source votes."""

import argparse
from collections import Counter
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import torch

from evaluation.calibrated_depth_pilot import (
    BASELINE_SHA256, CAMERA_SHA256, check_hash, invert, predicted_fields, score_build, substitute_depth,
)
from evaluation.calibrated_depth_support import read_frozen_calibration
from evaluation.camera_relative_pilot import DEVELOPMENT_SHA256, TRAIN_SHA256, cohort, common_checkpoint_settings
from evaluation.depth_prior_pilot import fixed_score, report_placement, secondary_receipts
from evaluation.material_swap import fingerprint
from evaluation.pretrained_lattice_phase import located_sets, preservation
from evaluation.pretrained_normal_audit import NORMAL_SHA256
from evaluation.pretrained_normal_pose import BASE_DEPTH, choose_rotation, read
from evaluation.pretrained_plane_continuity import receipt
from evaluation.pretrained_plane_smoothing import primary_inputs, secondary_inputs
from evaluation.secondary_depth_check import SECONDARY_SHA256
from training.dataset import digest, frame
from unrenderer.camera_relative import build_from_centers, load_reader, patch_rays
from unrenderer.native import NativeReader


MINIMUM_SUPPORT = .08
MINIMUM_MARGIN = .02
TIE_TOLERANCE = 1e-12
ZERO = (0, 0, 0)
MODES = ("baseline", "refined_fixed", "refined_source_alignment", "refined_ordinary")


def vote_shift(old_xyz, new_xyz, confidence):
    if not len(confidence) or len(old_xyz) != len(confidence) or old_xyz.shape != new_xyz.shape:
        raise ValueError("Expected paired nonempty native XYZ arrays")
    if not (np.isfinite(confidence).all() and (confidence > 0).all()):
        raise ValueError("Expected positive finite RGB evidence weights")
    deltas, groups = np.unique(old_xyz - new_xyz, axis=0, return_inverse=True)
    mass = np.bincount(groups, weights=confidence.astype(np.float64))
    fractions = mass / mass.sum()
    strongest = float(fractions.max())
    tied = np.flatnonzero(fractions >= strongest - TIE_TOLERANCE)
    index = min(tied, key=lambda i: (np.any(deltas[i] != 0), np.abs(deltas[i]).sum(), tuple(deltas[i])))
    shift = tuple(map(int, deltas[index]))
    support = float(fractions[index])
    runner_up = float(np.delete(fractions, index).max(initial=0))
    margin = support - runner_up
    accepted = support >= MINIMUM_SUPPORT and margin >= MINIMUM_MARGIN
    applied = shift if accepted else ZERO
    return applied, dict(total_patches=len(confidence), distinct_shifts=len(deltas), proposed_shift=shift,
                         applied_shift=applied, support_fraction=support, runner_up_fraction=runner_up,
                         margin=margin, accepted=accepted)


def virtual_grid(centers, valid, confidence):
    absolute = centers[valid]
    return np.rint(absolute - absolute[confidence[valid].argmax()]).astype(np.int64)


def report_changes(rows):
    groups = {}
    for row in rows:
        for mode, stats in row["changes_from_baseline"].items():
            mode_data = groups.setdefault(mode, {})
            for key, values in stats.items():
                mode_data.setdefault(key, Counter()).update(values)
    return groups


def evaluate_fold(args, entries, split, archived, fields, load_inputs, baseline, camera, saved, fit):
    rays = patch_rays(saved["size"], np.asarray(saved["intrinsic"]))
    materials = saved["materials"]
    source_archive = {row["id"]: row for row in archived["frames"]}
    archive_scores = {(arm, mode): {row["id"]: row for row in modes[mode]["frames"]}
                      for arm, modes in archived["builds"].items() if arm != "reference_pose"
                      for mode in ("fixed_v1_translation", "ordinary_per_arm_translation")}
    scores = {mode: [] for mode in MODES}
    rows = []
    for entry in entries:
        name = entry["id"]
        prior = source_archive[name]
        rgb = args.root / "frames" / name / "rgb.png"
        raw, normals, normal_sha = load_inputs(entry, rgb, fields[name])
        ids, confidence, _, depth, valid, ray, rotation = predicted_fields(rgb, baseline, camera, saved, rays)
        affine = substitute_depth(raw, depth, valid, fit)[0][BASE_DEPTH]
        refined, decision = choose_rotation(rotation, normals, valid)
        if decision != prior["selection"] or normal_sha != prior["normal_sha256"]:
            raise ValueError(f"Pose choice did not replay the pinned source evidence on {name}")
        old_centers, new_centers = invert(ray, affine, rotation), invert(ray, affine, refined)
        for centers in (old_centers, new_centers):
            if not np.array_equal((ids > 0) & np.isfinite(confidence) & np.isfinite(centers).all(-1), valid):
                raise ValueError(f"Source orientation changed common foreground support on {name}")
        old_votes = virtual_grid(old_centers, valid, confidence)
        new_votes = virtual_grid(new_centers, valid, confidence)
        delta, source = vote_shift(old_votes, new_votes, confidence[valid])
        old = build_from_centers(old_centers, ids, confidence, materials)
        new = build_from_centers(new_centers, ids, confidence, materials)
        if (fingerprint(old), fingerprint(new)) != (prior["builds"]["rgb_pose"], prior["builds"]["normal_refined_pose"]):
            raise ValueError(f"Frozen unshifted builds did not replay on {name}")

        # The source pose and integer delta are fixed before labels or registration scores enter.
        _, owners, visible = frame(args.root, entry, split)
        truth = {tuple(block["xyz_world"]): block["block_id"] for block in visible.values()}
        registration = archive_scores["rgb_pose", "fixed_v1_translation"][name]["registration"]
        registered = [a + b for a, b in zip(registration, delta, strict=True)]
        old_fixed = fixed_score(entry, old, owners, visible, truth, registration)
        new_fixed = fixed_score(entry, new, owners, visible, truth, registration)
        new_source = fixed_score(entry, new, owners, visible, truth, registered)
        ordinary = []
        for arm, build, fixed in (("rgb_pose", old, old_fixed), ("normal_refined_pose", new, new_fixed)):
            fitted = score_build(entry, build, owners, visible)
            fitted["registration"] = list(fitted["registration"])
            if (fixed != archive_scores[arm, "fixed_v1_translation"][name]
                    or fitted != archive_scores[arm, "ordinary_per_arm_translation"][name]):
                raise ValueError(f"Original fixed/ordinary controls did not replay: {arm} on {name}")
            ordinary.append(fitted)
        old_set = located_sets(old, owners, visible, truth, registration)
        frame_scores = dict(zip(MODES, (old_fixed, new_fixed, new_source, ordinary[1]), strict=True))
        changes = {}
        for mode in MODES:
            score = frame_scores[mode]
            scores[mode].append(score)
            if mode != "baseline":
                changes[mode] = preservation(old_set, located_sets(new, owners, visible, truth, score["registration"]))
        rows.append(dict(id=name, family=entry["family"], source=source, normal_sha256=normal_sha,
                         depth_sha256=fields[name]["depth_sha256"], controls_matched=True,
                         matches_truth_fitted_refined_translation=registered == ordinary[1]["registration"],
                         changes_from_baseline=changes))
        print(f"{split} {name}: source shift {delta}; archived controls replayed", flush=True)
    families = sorted({row["family"] for row in rows})
    return dict(producer_split=split, frames=rows, arms={mode: report_placement(result) for mode, result in scores.items()},
                changes_from_baseline=report_changes(rows), families={
                    family: report_changes([row for row in rows if row["family"] == family]) for family in families},
                nonzero_shifts_applied=sum(row["source"]["applied_shift"] != ZERO for row in rows),
                matched_ordinary_refined_translation=sum(row["matches_truth_fitted_refined_translation"] for row in rows))


@torch.inference_mode()
def analyze(args):
    start = perf_counter()
    torch.set_num_threads(1)
    check_hash(args.primary, DEVELOPMENT_SHA256)
    check_hash(args.secondary, SECONDARY_SHA256)
    archived = read(args.pose_receipt)
    provenance = archived["provenance"]
    if any(provenance[key] != value for key, value in dict(train=TRAIN_SHA256, primary=DEVELOPMENT_SHA256,
                                                           secondary=SECONDARY_SHA256).items()):
        raise ValueError("Source pose did not use the frozen comparison manifests")
    run = args.camera_run
    check_hash(run / "calibrated-depth.json", archived["calibration_sha256"])
    fit, _, primary_fields = read_frozen_calibration(run / "calibrated-depth.json")
    depth_cache = run / "source-depth-secondary"
    check_hash(depth_cache / "receipt.json", provenance["secondary_depth_receipt"])
    primary, secondary = cohort(args.primary), cohort(args.secondary)
    _, secondary_fields = secondary_receipts(depth_cache, run / "secondary-depth.json", secondary)
    normal_rows, receipt_sha = receipt(args.secondary_normals, args.secondary, NORMAL_SHA256)
    if receipt_sha != provenance["secondary_normal_receipt"] or archived["normal_sha256"] != NORMAL_SHA256:
        raise ValueError("Source pose did not use the expected normal fields")
    check_hash(run / "baseline.pt", BASELINE_SHA256)
    check_hash(run / "camera.pt", CAMERA_SHA256)
    weights = torch.load(run / "baseline.pt", map_location="cpu", weights_only=True)
    baseline = NativeReader(len(weights["materials"])).eval()
    baseline.load_state_dict(weights["weights"])
    camera, saved = load_reader(run / "camera.pt")
    common_checkpoint_settings(weights, saved, TRAIN_SHA256)

    def primary_source(entry, rgb, field):
        return primary_inputs(run / "v1-full", entry, rgb, field, provenance[entry["id"]])

    def secondary_source(entry, rgb, field):
        return secondary_inputs(depth_cache, args.secondary_normals, entry, rgb, field, normal_rows[entry["id"]])

    return dict(
        scope="Source-only coordinate reconciliation probe. A standalone reconstruction can use its own origin.",
        source_rule="For each common valid patch, subtract its refined rounded XYZ from its original rounded XYZ. "
                    "Use frozen v2 confidence as its vote weight. Round both arms around the same original RGB "
                    "anchor patch in their respective frames. Prefer zero on ties and require minimum support "
                    "and lead before changing the translation. This rigid integer shift cannot undo rotation.",
        scoring="Use the original V1 truth-score translation plus the source-derived delta. Keep the identical "
                "refined build across this comparison, its fixed original origin, and its ordinary independently "
                "fitted translation. Compare against the original RGB pose build.",
        thresholds=dict(support=MINIMUM_SUPPORT, margin=MINIMUM_MARGIN),
        pose_receipt_sha256=digest(args.pose_receipt), evaluator_sha256=digest(Path(__file__)),
        baseline_sha256=BASELINE_SHA256, camera_sha256=CAMERA_SHA256, normal_sha256=NORMAL_SHA256,
        folds=dict(primary=evaluate_fold(args, primary, "train", archived["folds"]["primary"], primary_fields,
                                         primary_source, baseline, camera, saved, fit),
                   secondary=evaluate_fold(args, secondary, "validation", archived["folds"]["secondary"],
                                           secondary_fields, secondary_source, baseline, camera, saved, fit)),
        elapsed_seconds=perf_counter() - start, device="cpu", torch=str(torch.__version__), numpy=np.__version__,
    )


def self_test():
    first = np.array([[0, 0, 0], [4, 3, 1], [5, 8, 2], [9, 2, 0]])
    second = np.array([[0, 0, 0], [3, 5, 1], [4, 10, 2], [8, 4, 0]])
    shift, source = vote_shift(first, second, np.array([1., 1., 1., 1.]))
    assert shift == (1, -2, 0) and source["support_fraction"] == .75
    shift, source = vote_shift(first[:2], second[:2], np.ones(2))
    assert shift == source["proposed_shift"] == ZERO and not source["accepted"]
    shift, source = vote_shift(first[:2], second[:2], np.array([.495, .505]))
    assert shift == ZERO and source["proposed_shift"] == (1, -2, 0) and not source["accepted"]
    valid = np.ones((1, 4), dtype=bool)
    np.testing.assert_array_equal(virtual_grid(first.reshape(1, 4, 3), valid, np.array([[.2, .5, .8, .9]])),
                                  first - first[-1])


def main():
    if sys.argv[1:] == ["--self-test"]:
        self_test()
        print("Source shift sign, zero tie, minimum lead and shared anchor tests passed")
        return
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "pose-receipt", "secondary-normals", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    for name, default in (("primary", "datasets/camera-relative/development.json"),
                          ("secondary", "datasets/camera-relative/secondary.json"),
                          ("camera-run", "runs/camera-pilot")):
        parser.add_argument("--" + name, type=Path, default=Path(default))
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Use a fresh output path")
    report = analyze(args)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
