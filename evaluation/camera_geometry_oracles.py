"""Separate camera-relative center-ray and depth errors with reference substitutions."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
import torch

from evaluation.camera_relative_pilot import cohort, common_checkpoint_settings
from evaluation.score import score
from evaluation.training_report import summarize, trace
from training.camera_relative import camera_targets
from training.dataset import digest, frame
from unrenderer.camera_relative import (
    build_from_centers, load_reader, patch_rays, predict_maps, world_centers,
)
from unrenderer.native import NativeReader, native_rgb


def invert(ray, depth, rotation):
    centers = np.concatenate((ray * depth[..., None], depth[..., None]), axis=-1)
    centers[~(np.isfinite(centers).all(-1) & (depth > 0))] = np.nan
    return centers @ rotation


@torch.inference_mode()
def analyze(args):
    torch.set_num_threads(1)
    baseline = torch.load(args.baseline, weights_only=True, map_location="cpu")
    reader, saved = load_reader(args.challenger)
    common_checkpoint_settings(baseline, saved, digest(args.train))
    model = NativeReader(len(baseline["materials"])).eval()
    model.load_state_dict(baseline["weights"])
    vocab = defaultdict(lambda: -1, {
        material: index + 1 for index, material in enumerate(saved["materials"])
    })
    intrinsic = np.asarray(saved["intrinsic"])
    rays = patch_rays(saved["size"], intrinsic)
    rows = {}
    diagnostics = []
    entries = cohort(args.development)
    if {e["family"] for e in entries} & {e["family"] for e in cohort(args.train)}:
        raise ValueError("Fitting and analysis families overlap")
    for entry in entries:
        rgb, owners, visible = frame(args.root, entry, "train")
        camera = json.loads((rgb.parent / "labels.json").read_text())["camera"]
        rotation = np.asarray(camera["world_to_camera_rotation"], dtype=np.float64)
        confidence, ids = model(native_rgb(rgb)[None])[0][0].softmax(0).max(0)
        confidence, ids = confidence.numpy(), ids.numpy()
        predicted = predict_maps(rgb, reader, saved)["votes"]
        targets, reference, _ = camera_targets(owners[2::4, 2::4], visible, camera, rays,
                                                vocab, 0)
        reference = np.moveaxis(reference, 0, -1)
        foreground = (ids > 0) & (targets != 0) & (predicted[..., 2] > 0)
        pred_z = predicted[..., 2]
        pred_ray = rays + predicted[..., :2] / np.where(pred_z > 0, pred_z, 1)[..., None]
        true_z = reference[..., 2]
        true_ray = rays + reference[..., :2] / np.where(true_z > 0, true_z, 1)[..., None]
        supplied_z = np.where(foreground, true_z, pred_z)
        supplied_ray = np.where(foreground[..., None], true_ray, pred_ray)
        target_material = {tuple(b["xyz_world"]): b["block_id"] for b in visible.values()}
        for name, ray, depth in (
            ("learned_true_pose", pred_ray, pred_z),
            ("reference_center_ray", supplied_ray, pred_z),
            ("reference_center_depth", pred_ray, supplied_z),
            ("both_reference", supplied_ray, supplied_z),
        ):
            centers = (world_centers(predicted, intrinsic, rotation) if name == "learned_true_pose"
                       else invert(ray, depth, rotation))
            build = build_from_centers(centers, ids, confidence, baseline["materials"])
            result = score(build, visible)
            traced = trace(build, owners, visible, result["registration"])
            row = dict(id=entry["id"], family=entry["family"], **result,
                       own=sum(own for own, _ in traced.values()),
                       own_id=sum(own and material == target_material.get(p)
                                  for p, (own, material) in traced.items()))
            rows.setdefault(name, []).append(row)
        delta_px = (true_ray[foreground] - pred_ray[foreground]) * np.diag(intrinsic)[:2]
        delta_z = pred_z[foreground] - true_z[foreground]
        diagnostics.append(dict(
            id=entry["id"], samples=int(foreground.sum()),
            center_pixel_error_median=float(np.median(np.linalg.norm(delta_px, axis=1))),
            depth_error_median_blocks=float(np.median(np.abs(delta_z))),
            depth_bias_median_blocks=float(np.median(delta_z))))
        print(entry["id"], flush=True)
    return dict(development_sha256=digest(args.development), baseline_sha256=digest(args.baseline),
                challenger_sha256=digest(args.challenger),
                scope="Reference pose for all arms. Ray and depth oracles substitute only on matching reference foreground.",
                arms={name: dict(**summarize(items), frames=items) for name, items in rows.items()},
                patch_errors=diagnostics)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "train", "development", "baseline", "challenger", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    result = analyze(args)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as file:
        json.dump(result, file, indent=2, allow_nan=False)
        file.write("\n")
