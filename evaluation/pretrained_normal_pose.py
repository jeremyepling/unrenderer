"""Test a fixed upright RGB camera refinement using frozen MoGe normal agreement."""

import argparse
from itertools import product
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import torch

from evaluation.calibrated_depth_pilot import (
    BASELINE_SHA256, CAMERA_SHA256, check_hash, invert, predicted_fields, read_camera, score_build, substitute_depth,
)
from evaluation.calibrated_depth_support import read_frozen_calibration
from evaluation.camera_relative_pilot import (
    DEVELOPMENT_SHA256, TRAIN_SHA256, cohort, common_checkpoint_settings, pose_angles, rotation_error,
)
from evaluation.depth_prior_pilot import fixed_score, report_placement, secondary_receipts
from evaluation.material_swap import fingerprint
from evaluation.pretrained_normal_audit import NORMAL_SHA256
from evaluation.pretrained_plane_continuity import receipt
from evaluation.pretrained_plane_smoothing import primary_inputs, secondary_inputs
from evaluation.secondary_depth_check import SECONDARY_SHA256
from training.dataset import digest, frame
from unrenderer.camera_relative import build_from_centers, load_reader, patch_rays, rotation_from_forward
from unrenderer.native import NativeReader


BASE_DEPTH = "v1_global_affine"
ARMS = ("rgb_pose", "normal_refined_pose", "reference_pose")
YAW_OFFSETS = (-12, -6, 0, 6, 12)
PITCH_OFFSETS = (-8, -4, 0, 4, 8)
NORMAL_STRIDE = 4
MIN_NORMAL_SAMPLES = 64
MAX_AXIS_LOSS = .10
MIN_LOSS_IMPROVEMENT = .002
LOSS_TIE_TOLERANCE = 1e-12


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def upright_rotation(yaw_deg, pitch_deg):
    yaw, pitch = np.deg2rad((yaw_deg, pitch_deg))
    return rotation_from_forward((-np.sin(yaw) * np.cos(pitch), -np.sin(pitch), -np.cos(yaw) * np.cos(pitch)))


def axis_loss(samples, rotation):
    alignment = np.max(np.abs(samples @ rotation), axis=1)
    return float(np.clip(1 - alignment, 0, MAX_AXIS_LOSS).mean())


def choose_rotation(rotation, normals, valid):
    lengths = np.linalg.norm(normals, axis=-1)
    keep = valid & np.isfinite(normals).all(-1) & (lengths > 1e-8)
    samples = (normals[keep] / lengths[keep, None])[::NORMAL_STRIDE].astype(np.float64)
    if len(samples) < MIN_NORMAL_SAMPLES:
        return rotation, dict(sampled_patches=len(samples), proposed_offset_degrees=[0, 0],
                              applied_offset_degrees=[0, 0], reason="insufficient valid normal samples")
    yaw, pitch = pose_angles(rotation)
    candidates = []
    for dy, dp in product(YAW_OFFSETS, PITCH_OFFSETS):
        if abs(pitch + dp) >= 89 and (dy, dp) != (0, 0):
            continue
        candidate = upright_rotation(yaw + dy, pitch + dp) if (dy, dp) != (0, 0) else rotation
        candidates.append((axis_loss(samples, candidate), dy, dp, candidate))
    optimum = min(row[0] for row in candidates)
    tied = [row for row in candidates if row[0] <= optimum + LOSS_TIE_TOLERANCE]
    best, dy, dp, proposed = min(tied, key=lambda row: (row[1] ** 2 + row[2] ** 2, row[1], row[2]))
    before = axis_loss(samples, rotation)
    apply = (dy, dp) != (0, 0) and before - best >= MIN_LOSS_IMPROVEMENT
    selected = proposed if apply else rotation
    return selected, dict(
        sampled_patches=len(samples), tested_orientations=len(candidates), proposed_offset_degrees=[dy, dp],
        applied_offset_degrees=[dy, dp] if apply else [0, 0], original_axis_loss=before,
        best_axis_loss=best, selected_axis_loss=best if apply else before,
        reason="applied" if apply else "below minimum improvement or original orientation won",
    )


def camera_row(rotation, truth):
    return dict(yaw_pitch_degrees=pose_angles(rotation), angle_error_degrees=rotation_error(rotation, truth))


def count_poses(rows):
    report = {}
    for arm in ARMS:
        errors = np.array([row["camera"][arm]["angle_error_degrees"] for row in rows])
        report[arm] = dict(mean_angle_error_degrees=float(errors.mean()), median_angle_error_degrees=float(np.median(errors)),
                           within_2_degrees=int((errors <= 2).sum()), within_5_degrees=int((errors <= 5).sum()))
    old = np.array([row["camera"]["rgb_pose"]["angle_error_degrees"] for row in rows])
    new = np.array([row["camera"]["normal_refined_pose"]["angle_error_degrees"] for row in rows])
    return dict(**report, apply_count=sum(row["selection"]["reason"] == "applied" for row in rows),
                improved=int((new < old - 1e-8).sum()), worsened=int((new > old + 1e-8).sum()))


def evaluate_fold(args, entries, split, archived, fields, read_inputs, baseline, camera, saved, fit):
    rays = patch_rays(saved["size"], np.asarray(saved["intrinsic"]))
    materials = saved["materials"]
    rows = []
    scored = {arm: {"fixed_v1_translation": [], "ordinary_per_arm_translation": []} for arm in ARMS}
    for entry in entries:
        name = entry["id"]
        rgb = args.root / "frames" / name / "rgb.png"
        raw, normal, normal_sha = read_inputs(entry, rgb, fields[name])
        ids, confidence, _, local_depth, valid, ray, rgb_rotation = predicted_fields(rgb, baseline, camera, saved, rays)
        depth = substitute_depth(raw, local_depth, valid, fit)[0][BASE_DEPTH]
        if normal.shape != (*valid.shape, 3):
            raise ValueError(f"Normal field did not use the same native evidence grid: {name}")
        refined, selection = choose_rotation(rgb_rotation, normal, valid)

        def decode(rotation):
            centers = invert(ray, depth, rotation)
            if not np.array_equal(valid, (ids > 0) & np.isfinite(confidence) & np.isfinite(centers).all(-1)):
                raise ValueError(f"Orientation changed the common foreground support: {name}")
            return build_from_centers(centers, ids, confidence, materials)

        builds = dict(rgb_pose=decode(rgb_rotation), normal_refined_pose=decode(refined))
        if selection["applied_offset_degrees"] == [0, 0] and builds["rgb_pose"] != builds["normal_refined_pose"]:
            raise ValueError("The exact original RGB rotation did not reproduce its original build")

        # Both RGB-only builds are fixed before reference camera or ownership is read.
        _, owners, visible = frame(args.root, entry, split)
        truth = {tuple(block["xyz_world"]): block["block_id"] for block in visible.values()}
        reference = np.asarray(read_camera(rgb)["world_to_camera_rotation"])
        builds["reference_pose"] = decode(reference)
        poses = dict(rgb_pose=rgb_rotation, normal_refined_pose=refined, reference_pose=reference)
        registration = archived[name]["registration"]
        for arm, build in builds.items():
            fixed = fixed_score(entry, build, owners, visible, truth, registration)
            ordinary = score_build(entry, build, owners, visible)
            if arm == "rgb_pose" and (fixed != archived[name] or dict(ordinary, registration=list(ordinary["registration"])) != fixed):
                raise ValueError(f"The archived baseline did not exactly replay: {name}")
            scored[arm]["fixed_v1_translation"].append(fixed)
            scored[arm]["ordinary_per_arm_translation"].append(ordinary)
        rows.append(dict(id=name, family=entry["family"], normal_sha256=normal_sha,
                         depth_sha256=fields[name]["depth_sha256"], selection=selection, valid_patches=int(valid.sum()),
                         normal_model_id="moge-2-vits", baseline_exact_replay=True,
                         builds={arm: fingerprint(build) for arm, build in builds.items()},
                         camera={arm: camera_row(rotation, reference) for arm, rotation in poses.items()}))
        print(f"{split} {name}: native control replayed and upright pose scored", flush=True)
    families = sorted({row["family"] for row in rows})
    return dict(producer_split=split, poses=dict(**count_poses(rows), families={
                    family: count_poses([row for row in rows if row["family"] == family]) for family in families}),
                frames=rows, builds={arm: {mode: report_placement(scores) for mode, scores in modes.items()}
                                      for arm, modes in scored.items()})


@torch.inference_mode()
def analyze(args):
    start = perf_counter()
    torch.set_num_threads(1)
    check_hash(args.primary, DEVELOPMENT_SHA256)
    check_hash(args.secondary, SECONDARY_SHA256)
    primary, secondary = cohort(args.primary), cohort(args.secondary)
    provenance = read(args.continuity)["provenance"]
    expected = dict(train=TRAIN_SHA256, primary=DEVELOPMENT_SHA256, secondary=SECONDARY_SHA256)
    if any(provenance[key] != value for key, value in expected.items()):
        raise ValueError("Normal provenance does not match the frozen manifest folds")
    normal_rows, normal_receipt = receipt(args.secondary_normals, args.secondary, NORMAL_SHA256)
    if normal_receipt != provenance["secondary_normal_receipt"]:
        raise ValueError("Unexpected frozen secondary normals")
    run = args.camera_run
    fit, primary_archive, primary_fields = read_frozen_calibration(run / "calibrated-depth.json")
    depth_cache = run / "source-depth-secondary"
    secondary_archive, secondary_fields = secondary_receipts(depth_cache, run / "secondary-depth.json", secondary)
    check_hash(depth_cache / "receipt.json", provenance["secondary_depth_receipt"])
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
        scope="No-fit, source-only upright rotation search using fixed V1 affine depth, V4 rays and baseline V2 evidence.",
        rule="For each upright yaw-pitch candidate, average clipped 1 minus max absolute camera-normal agreement "
             "over the three world axes. Use every fourth valid foreground normal in row-major order. "
             "Tie to the closest RGB orientation; apply only a strictly nonzero orientation with sufficient loss gain.",
        angle_error="Geodesic difference of orientation matrices in degrees. Reference pose is a labelled diagnostic only.",
        registration="Primary claim uses the same archived V1 RGB translation. Also report the ordinary score "
                     "with one position-only translation per output.",
        search=dict(yaw_offset_degrees=YAW_OFFSETS, pitch_offset_degrees=PITCH_OFFSETS, sample_stride=NORMAL_STRIDE,
                    minimum_normal_samples=MIN_NORMAL_SAMPLES, axis_loss_cap=MAX_AXIS_LOSS,
                    minimum_loss_improvement=MIN_LOSS_IMPROVEMENT, tie_tolerance=LOSS_TIE_TOLERANCE),
        calibration_sha256=digest(run / "calibrated-depth.json"), continuity_receipt_sha256=digest(args.continuity),
        provenance=provenance, baseline_sha256=BASELINE_SHA256, camera_sha256=CAMERA_SHA256,
        normal_sha256=NORMAL_SHA256, evaluator_sha256=digest(Path(__file__)),
        folds=dict(primary=evaluate_fold(args, primary, "train", primary_archive[BASE_DEPTH], primary_fields,
                                         primary_source, baseline, camera, saved, fit),
                   secondary=evaluate_fold(args, secondary, "validation", secondary_archive[BASE_DEPTH], secondary_fields,
                                           secondary_source, baseline, camera, saved, fit)),
        elapsed_seconds=perf_counter() - start, device="cpu", torch=str(torch.__version__), numpy=np.__version__,
    )


def self_test():
    angles = [(0, 0), (90, 0), (-37, 24), (103, -17)]
    np.testing.assert_allclose([pose_angles(upright_rotation(*angle)) for angle in angles], angles, atol=1e-12)
    np.testing.assert_allclose(upright_rotation(90, 0)[2], [-1, 0, 0], atol=1e-12)
    np.testing.assert_allclose(upright_rotation(0, 30)[2], [0, -.5, -np.sqrt(3) / 2], atol=1e-12)
    baseline = upright_rotation(11, 20)
    camera_truth = upright_rotation(23, 12)
    normals = np.resize(camera_truth.T, (12, 24, 3))
    valid = np.ones(normals.shape[:2], dtype=bool)
    chosen, audit = choose_rotation(baseline, normals, valid)
    np.testing.assert_allclose(chosen, camera_truth, atol=1e-12)
    assert audit["applied_offset_degrees"] == [12, -8]
    aligned = np.resize(baseline.T, normals.shape)
    selected, audit = choose_rotation(baseline, aligned, valid)
    assert selected is baseline and audit["applied_offset_degrees"] == [0, 0]
    selected, audit = choose_rotation(baseline, normals, np.zeros_like(valid))
    assert selected is baseline and audit["sampled_patches"] == 0


def main():
    if sys.argv[1:] == ["--self-test"]:
        self_test()
        print("Upright pose signs, known normal refinement, exact unchanged rotation and empty support passed")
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
        parser.error("Use a fresh private report path")
    report = analyze(args)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
