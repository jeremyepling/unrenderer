"""Complete the matched two-by-two frozen depth and camera-normal comparison."""

import argparse
from collections import Counter
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from evaluation.calibrated_depth_pilot import (
    BASELINE_SHA256, CAMERA_SHA256, check_hash, predicted_fields, score_build,
)
from evaluation.calibrated_depth_support import read_frozen_calibration
from evaluation.camera_relative_pilot import DEVELOPMENT_SHA256, TRAIN_SHA256, cohort, common_checkpoint_settings
from evaluation.depth_prior_pilot import fixed_score, report_placement, secondary_receipts
from evaluation.material_swap import fingerprint
from evaluation.pretrained_lattice_phase import located_sets, preservation
from evaluation.pretrained_normal_audit import NORMAL_SHA256
from evaluation.pretrained_normal_pose import choose_rotation, read
from evaluation.pretrained_plane_continuity import receipt
from evaluation.pretrained_plane_smoothing import primary_inputs, secondary_inputs
from evaluation.secondary_depth_check import SECONDARY_SHA256
from training.dataset import digest, frame
from unrenderer.camera_relative import build_from_centers, load_reader, patch_rays, world_centers
from unrenderer.native import NativeReader


POSE_RECEIPT_SHA256 = "d4c86d0c6a2ff45fc4181b24c488fd8a00c8560fd527a87da19860d66f9cd487"


def score_fold(args, entries, split, load_maps, raw_controls, pose_report, model, camera, saved):
    intrinsic = np.asarray(saved["intrinsic"])
    rays = patch_rays(saved["size"], intrinsic)
    prior_pose = {row["id"]: row for row in pose_report["frames"]}
    ordinary_rows, fixed_rows, frozen_rows = [], [], []
    paired_all = {}
    for entry in entries:
        identifier = entry["id"]
        rgb = args.root / "frames" / identifier / "rgb.png"
        _, normal, field_sha = load_maps(entry, rgb)
        ids, confidence, votes, _, valid, _, original_rotation = predicted_fields(rgb, model, camera, saved, rays)
        refined_rotation, selection = choose_rotation(original_rotation, normal, valid)
        archived = prior_pose[identifier]
        if selection != archived["selection"] or field_sha != archived["normal_sha256"]:
            raise ValueError(f"MoGe source selection does not replay: {identifier}")

        def decode(rotation):
            centers = world_centers(votes, intrinsic, rotation)
            candidate_mask = (ids > 0) & np.isfinite(confidence) & np.isfinite(centers).all(-1)
            if not np.array_equal(candidate_mask, valid):
                raise ValueError(f"A rotation changed frozen foreground support: {identifier}")
            return build_from_centers(centers, ids, confidence, saved["materials"])

        original, refined = decode(original_rotation), decode(refined_rotation)

        # Pose, depth, phase, winners, and ID are fixed before reference scoring.
        _, owners, visible = frame(args.root, entry, split)
        truth = {tuple(block["xyz_world"]): block["block_id"] for block in visible.values()}
        base = score_build(entry, original, owners, visible)
        base["registration"] = list(base["registration"])
        if base != raw_controls[identifier]:
            raise ValueError(f"Frozen RGB-depth control does not replay: {identifier}")
        ordinary = score_build(entry, refined, owners, visible)
        fixed = fixed_score(entry, refined, owners, visible, truth, base["registration"])
        preservation_rows = {}
        for name, result in (("ordinary", ordinary), ("fixed_rgb_origin", fixed)):
            paired = preservation(located_sets(original, owners, visible, truth, base["registration"]),
                                  located_sets(refined, owners, visible, truth, result["registration"]))
            preservation_rows[name] = paired
            for field, counts in paired.items():
                paired_all.setdefault(name, {}).setdefault(field, Counter()).update(counts)
        ordinary_rows.append(ordinary)
        fixed_rows.append(fixed)
        frozen_rows.append(base)
        paired_all.setdefault("frames", []).append(dict(id=identifier, family=entry["family"],
                   original_sha256=fingerprint(original), refined_sha256=fingerprint(refined),
                   original_registration=base["registration"], refined_registration=ordinary["registration"],
                   preservation=preservation_rows))

    prior = pose_report["builds"]
    return dict(producer_split=split, ordinary=dict(rgb_only=report_placement(frozen_rows),
                    normals_only=report_placement(ordinary_rows),
                    depth_only=prior["rgb_pose"]["ordinary_per_arm_translation"],
                    depth_and_normals=prior["normal_refined_pose"]["ordinary_per_arm_translation"]),
                normal_only_at_old_rgb_depth_origin=report_placement(fixed_rows), paired=paired_all)


@torch.inference_mode()
def run(args):
    start = perf_counter()
    run_dir = args.camera_run
    torch.set_num_threads(1)
    check_hash(args.primary, DEVELOPMENT_SHA256)
    check_hash(args.secondary, SECONDARY_SHA256)
    check_hash(args.pose_receipt, POSE_RECEIPT_SHA256)
    check_hash(run_dir / "baseline.pt", BASELINE_SHA256)
    check_hash(run_dir / "camera.pt", CAMERA_SHA256)
    base_weights = torch.load(run_dir / "baseline.pt", map_location="cpu", weights_only=True)
    model = NativeReader(len(base_weights["materials"])).eval()
    model.load_state_dict(base_weights["weights"])
    camera, saved = load_reader(run_dir / "camera.pt")
    common_checkpoint_settings(base_weights, saved, TRAIN_SHA256)
    primary = cohort(args.primary)
    secondary = cohort(args.secondary)
    old_pose = read(args.pose_receipt)
    provenance = old_pose["provenance"]
    _, primary_controls, primary_fields = read_frozen_calibration(run_dir / "calibrated-depth.json")
    secondary_depth_dir = run_dir / "source-depth-secondary"
    secondary_controls, secondary_fields = secondary_receipts(secondary_depth_dir, run_dir / "secondary-depth.json", secondary)
    secondary_normal_rows, normal_receipt = receipt(args.secondary_normals, args.secondary, NORMAL_SHA256)
    if normal_receipt != provenance["secondary_normal_receipt"]:
        raise ValueError("Secondary source normals do not match the pose run")

    def primary_maps(entry, rgb):
        identifier = entry["id"]
        return primary_inputs(run_dir / "v1-full", entry, rgb, primary_fields[identifier], provenance[identifier])

    def secondary_maps(entry, rgb):
        identifier = entry["id"]
        return secondary_inputs(secondary_depth_dir, args.secondary_normals, entry, rgb,
                                secondary_fields[identifier], secondary_normal_rows[identifier])

    return dict(scope="Matched 2×2 source comparison on the same frozen development families. Replayed the RGB "
                      "raw depth control and the exact MoGe pose decisions. The two frozen affine cells come "
                      "from the pinned pose receipt whose controls already reproduced on all images.",
                pose_receipt_sha256=digest(args.pose_receipt), evaluator_sha256=digest(Path(__file__)),
                folds=dict(primary=score_fold(args, primary, "train", primary_maps, primary_controls["learned_depth"],
                          old_pose["folds"]["primary"], model, camera, saved),
                           secondary=score_fold(args, secondary, "validation", secondary_maps,
                          secondary_controls["learned_depth"], old_pose["folds"]["secondary"], model, camera, saved)),
                elapsed_seconds=perf_counter() - start, device="cpu", torch=str(torch.__version__))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "pose-receipt", "secondary-normals", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    for name, value in (("camera-run", "runs/camera-pilot"), ("primary", "datasets/camera-relative/development.json"),
                        ("secondary", "datasets/camera-relative/secondary.json")):
        parser.add_argument("--" + name, type=Path, default=Path(value))
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Use a fresh private receipt path")
    contents = json.dumps(run(args), indent=2, allow_nan=False)
    with args.out.open("x", encoding="utf-8") as result:
        result.write(contents + "\n")


if __name__ == "__main__":
    main()
