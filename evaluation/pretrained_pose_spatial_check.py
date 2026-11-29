"""Check whether frozen normal-derived pose support transfers across image halves."""

import argparse
from inspect import unwrap
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from evaluation.calibrated_depth_pilot import (BASELINE_SHA256, CAMERA_SHA256, check_hash,
                                               predicted_fields, read_camera)
from evaluation.calibrated_depth_support import read_frozen_calibration
from evaluation.camera_relative_pilot import DEVELOPMENT_SHA256, TRAIN_SHA256, cohort, common_checkpoint_settings, rotation_error
from evaluation.depth_prior_pilot import secondary_receipts
from evaluation.pretrained_normal_audit import NORMAL_SHA256
from evaluation.pretrained_normal_pose import (LOSS_TIE_TOLERANCE, MAX_AXIS_LOSS, MIN_LOSS_IMPROVEMENT,
                                               MIN_NORMAL_SAMPLES, NORMAL_STRIDE, PITCH_OFFSETS, YAW_OFFSETS,
                                               camera_row, choose_rotation, read)
from evaluation.pretrained_plane_continuity import receipt
from evaluation.pretrained_plane_smoothing import primary_inputs, secondary_inputs
from evaluation.secondary_depth_check import SECONDARY_SHA256
from training.dataset import digest, frame
from unrenderer.camera_relative import load_reader, patch_rays
from unrenderer.native import NativeReader


POSE_RECEIPT_SHA256 = "d4c86d0c6a2ff45fc4181b24c488fd8a00c8560fd527a87da19860d66f9cd487"
AGREEMENT_DEGREES = 6.0
COMPARISON_EPSILON = 1e-8


def spatial_masks(valid):
    left = np.arange(valid.shape[1]) < valid.shape[1] // 2
    return valid & left, valid & ~left


def angular_disagreement(left, right):
    return 0.0 if np.array_equal(left, right) else rotation_error(left, right)


def pose_switch(audit):
    return audit["applied_offset_degrees"] != [0, 0]


def agreement(rows):
    return dict(frames=len(rows), within_6_degrees=sum(row["halves_within_6_degrees"] for row in rows),
                median_disagreement_degrees=float(np.median([row["half_disagreement_degrees"] for row in rows]))
                if rows else None)


def summarize(rows):
    both_supported = [row for row in rows if row["both_halves_sampled_enough"]]
    switched_halves = [row for row in both_supported if row["left_switched"] or row["right_switched"]]
    full_switches = [row for row in rows if row["full_switched"]]
    both_switched = [row for row in both_supported if row["left_switched"] and row["right_switched"]]
    worsening = [row for row in rows if row["full_minus_rgb_error_degrees"] >= AGREEMENT_DEGREES - COMPARISON_EPSILON]
    discordant = [row for row in both_supported if not row["halves_within_6_degrees"]]
    remaining = [row for row in rows if row["camera"]["full"]["angle_error_degrees"] > AGREEMENT_DEGREES + COMPARISON_EPSILON]
    return dict(
        frame_count=len(rows), switches={label: sum(row[f"{label}_switched"] for row in rows)
                                        for label in ("full", "left", "right")},
        insufficient_samples={side: sum(row[side]["sampled_patches"] < MIN_NORMAL_SAMPLES for row in rows)
                              for side in ("left", "right")},
        agreement=dict(all_pairs=agreement(rows), both_supported=agreement(both_supported),
                       either_half_switched=agreement(switched_halves), both_halves_switched=agreement(both_switched),
                       full_switched=agreement(full_switches)),
        full_improved=sum(row["full_minus_rgb_error_degrees"] < -COMPARISON_EPSILON for row in rows),
        full_worsened=sum(row["full_minus_rgb_error_degrees"] > COMPARISON_EPSILON for row in rows),
        median_full_minus_rgb_error_degrees=float(np.median([row["full_minus_rgb_error_degrees"] for row in rows])),
        truth_error={arm: dict(median_degrees=float(np.median([row["camera"][arm]["angle_error_degrees"] for row in rows])),
                               within_2_degrees=sum(row["camera"][arm]["angle_error_degrees"] <= 2 for row in rows))
                     for arm in ("rgb", "full", "left", "right")},
        major_failures=dict(
            halves_disagree_above_6=[dict(id=row["id"], degrees=row["half_disagreement_degrees"]) for row in discordant],
            full_worsens_by_6_or_more=[dict(id=row["id"], degrees=row["full_minus_rgb_error_degrees"]) for row in worsening],
            full_error_above_6=[dict(id=row["id"], degrees=row["camera"]["full"]["angle_error_degrees"]) for row in remaining]),
    )


def replay_fold(args, entries, split, fields, load_inputs, baseline, camera, saved, archived):
    rays = patch_rays(saved["size"], np.asarray(saved["intrinsic"]))
    rows = []
    for entry in entries:
        name = entry["id"]
        source = args.root / "frames" / name / "rgb.png"
        _, normals, normal_sha = load_inputs(entry, source, fields[name])
        _, _, _, _, valid, _, rgb_rotation = predicted_fields(source, baseline, camera, saved, rays)
        full_rotation, full = choose_rotation(rgb_rotation, normals, valid)
        previous = archived[name]
        if (normal_sha, int(valid.sum()), full) != (previous["normal_sha256"], previous["valid_patches"], previous["selection"]):
            raise ValueError(f"Full-image source chooser no longer matches the frozen pose receipt: {name}")
        left_mask, right_mask = spatial_masks(valid)
        left_rotation, left = choose_rotation(rgb_rotation, normals, left_mask)
        right_rotation, right = choose_rotation(rgb_rotation, normals, right_mask)
        gap = angular_disagreement(left_rotation, right_rotation)

        # The full-image and split-half source choices are complete before pose truth is read.
        rgb, _, _ = frame(args.root, entry, split)
        truth = np.asarray(read_camera(rgb)["world_to_camera_rotation"])
        score = {label: camera_row(rotation, truth) for label, rotation in (
            ("rgb", rgb_rotation), ("full", full_rotation), ("left", left_rotation), ("right", right_rotation))}
        if (score["rgb"], score["full"]) != (previous["camera"]["rgb_pose"], previous["camera"]["normal_refined_pose"]):
            raise ValueError(f"Full-image rotation score no longer matches the frozen receipt: {name}")
        rows.append(dict(id=name, family=entry["family"], frame_sha256=entry["frame_sha256"], normal_sha256=normal_sha,
                         full=full, left=left, right=right, camera=score, full_exact_replay=True,
                         full_switched=pose_switch(full), left_switched=pose_switch(left), right_switched=pose_switch(right),
                         left_valid_patches=int(left_mask.sum()), right_valid_patches=int(right_mask.sum()),
                         half_disagreement_degrees=gap, halves_within_6_degrees=gap <= AGREEMENT_DEGREES + COMPARISON_EPSILON,
                         both_halves_sampled_enough=min(left["sampled_patches"], right["sampled_patches"]) >= MIN_NORMAL_SAMPLES,
                         full_minus_rgb_error_degrees=score["full"]["angle_error_degrees"] - score["rgb"]["angle_error_degrees"]))
        print(f"{split} {name}: full chooser exact replay; halves {gap:.2f} degrees apart", flush=True)
    return dict(producer_split=split, **summarize(rows), frames=rows)


@torch.inference_mode()
def analyze(args):
    start = perf_counter()
    torch.set_num_threads(1)
    run = args.camera_run
    hashes = {name: check_hash(path, expected) for name, path, expected in (
        ("primary", args.primary, DEVELOPMENT_SHA256), ("secondary", args.secondary, SECONDARY_SHA256),
        ("baseline", run / "baseline.pt", BASELINE_SHA256), ("camera", run / "camera.pt", CAMERA_SHA256),
        ("pose_receipt", args.pose_receipt, POSE_RECEIPT_SHA256))}
    previous = read(args.pose_receipt)
    search = dict(yaw_offset_degrees=list(YAW_OFFSETS), pitch_offset_degrees=list(PITCH_OFFSETS),
                  sample_stride=NORMAL_STRIDE, minimum_normal_samples=MIN_NORMAL_SAMPLES, axis_loss_cap=MAX_AXIS_LOSS,
                  minimum_loss_improvement=MIN_LOSS_IMPROVEMENT, tie_tolerance=LOSS_TIE_TOLERANCE)
    if previous["search"] != search:
        raise ValueError("Pose chooser thresholds or bank differ from the archived runs")
    primary, secondary = map(cohort, (args.primary, args.secondary))
    if (len(primary), len(secondary)) != (16, 16) or {entry["family"] for entry in primary} & {
            entry["family"] for entry in secondary}:
        raise ValueError("Expected both disjoint 16-frame development folds")
    provenance = previous["provenance"]
    normal_rows, secondary_normal_receipt = receipt(args.secondary_normals, args.secondary, NORMAL_SHA256)
    if secondary_normal_receipt != provenance["secondary_normal_receipt"]:
        raise ValueError("Secondary MoGe cache differs from the archived pose chooser")
    _, _, primary_fields = read_frozen_calibration(run / "calibrated-depth.json")
    secondary_depth = run / "source-depth-secondary"
    _, secondary_fields = secondary_receipts(secondary_depth, run / "secondary-depth.json", secondary)
    check_hash(secondary_depth / "receipt.json", provenance["secondary_depth_receipt"])
    weights = torch.load(run / "baseline.pt", map_location="cpu", weights_only=True)
    baseline = NativeReader(len(weights["materials"])).eval()
    baseline.load_state_dict(weights["weights"])
    camera, saved = load_reader(run / "camera.pt")
    common_checkpoint_settings(weights, saved, TRAIN_SHA256)

    def score_fold(entries, split, fold, fields, load_inputs):
        old = {row["id"]: row for row in previous["folds"][fold]["frames"]}
        if old.keys() != {entry["id"] for entry in entries}:
            raise ValueError(f"Frozen pose receipt omits entries in {fold}")
        return replay_fold(args, entries, split, fields, load_inputs, baseline, camera, saved, old)

    return dict(
        scope="No-fit spatial source-support audit of the existing normal pose chooser. No build variant or runtime decision.",
        split_rule="Use a fixed image midpoint, left columns 0–179 and right columns 180–359 of the 360-wide evidence "
                   "grid. Apply the unchanged sampler and thresholds independently on each half's predicted foreground.",
        dependence="Both halves use the same RGB pose and whole-image cached normals. Their samples are disjoint but "
                   "the original model's receptive field is shared.",
        disagreement="Geodesic angle between half-selected orientations. Include all pairs and report subsets with "
                     "enough support and nonzero adjustments separately.",
        threshold_degrees=AGREEMENT_DEGREES, search=search, artifact_sha256={**hashes, "secondary_normals": secondary_normal_receipt},
        code_sha256={name: digest(Path(unwrap(operation).__code__.co_filename)) for name, operation in {
            "audit": analyze, "chooser": choose_rotation, "frozen_maps": predicted_fields, "truth_score": camera_row}.items()},
        folds=dict(primary=score_fold(primary, "train", "primary", primary_fields,
                                     lambda e, rgb, field: primary_inputs(run / "v1-full", e, rgb, field, provenance[e["id"]])),
                   secondary=score_fold(secondary, "validation", "secondary", secondary_fields,
                                       lambda e, rgb, field: secondary_inputs(secondary_depth, args.secondary_normals,
                                                                             e, rgb, field, normal_rows[e["id"]]))),
        elapsed_seconds=perf_counter() - start, device="cpu", torch=str(torch.__version__), numpy=np.__version__,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    for name, default in (("camera-run", "runs/camera-pilot"), ("primary", "datasets/camera-relative/development.json"),
                          ("secondary", "datasets/camera-relative/secondary.json"),
                          ("secondary-normals", "runs/pretrained-cues/normal-cache-secondary"),
                          ("pose-receipt", "runs/pretrained-cues/normal-pose.json")):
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
