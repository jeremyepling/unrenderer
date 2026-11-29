"""Fit the native RGB camera-relative reader on a frozen training manifest."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from unrenderer.camera_relative import (CHECKPOINT_VERSION, PATCH_SIZE, CameraRelativeReader,
                                        patch_rays, rotation_from_forward)
from unrenderer.native import native_rgb
from .dataset import digest, frame
from .train import ownership_loss


SIZE = (360, 225)
SAMPLE_INDEX = 2


def camera_targets(sampled_owners, visible, camera, rays, vocabulary, depth_offset):
    """Project only the owning blocks of sampled first-visible patches."""
    classes = np.zeros(sampled_owners.shape, dtype=np.int64)
    geometry = np.zeros((*sampled_owners.shape, 3), dtype=np.float32)
    owner_blocks = np.zeros_like(classes)
    foreground = sampled_owners > 0
    ids, inverse = np.unique(sampled_owners[foreground], return_inverse=True)
    blocks = [visible[int(fid)] for fid in ids]
    if not blocks:
        raise ValueError("Training image has no sampled visible blocks")
    centers = np.asarray([block["xyz_world"] for block in blocks], dtype=np.float64) + 0.5
    rotation = np.asarray(camera["world_to_camera_rotation"])
    camera_centers = (centers - camera["eye_world"]) @ rotation.T
    if not (np.isfinite(camera_centers).all() and (camera_centers[:, 2] > 0).all()):
        raise ValueError("Visible block centers must be finite and in front of the camera")

    samples = camera_centers[inverse]
    # Work in blocks on the center-depth plane to balance lateral and depth units.
    lateral = samples[:, :2] - rays[foreground] * samples[:, 2:]
    geometry[foreground] = np.column_stack((lateral, samples[:, 2] - depth_offset))
    classes[foreground] = np.asarray([vocabulary[block["block_id"]] for block in blocks])[inverse]
    owner_blocks[foreground] = np.asarray([block["id"] for block in blocks])[inverse]
    return classes, np.moveaxis(geometry, -1, 0), owner_blocks


def read_training_captures(root, entries):
    captures = []
    material_ids = set()
    preset_rotations = {}
    intrinsics = []
    depths = []
    for entry in entries:
        rgb, owners, visible = frame(root, entry, "train")
        camera = json.loads((rgb.parent / "labels.json").read_text())["camera"]
        receipt = json.loads((rgb.parent / "frame.json").read_text())
        if (camera["image_size"] != [PATCH_SIZE * n for n in SIZE] or
                camera["camera_axes"] != ["right", "down", "forward"] or
                camera["pixel_center_offset"] != [0.5, 0.5] or
                camera["depth_unit"] != "blocks along camera forward"):
            raise ValueError(f"Unrecognized native camera convention on {entry['id']}")
        rotation = np.asarray(camera["world_to_camera_rotation"])
        if not np.allclose(rotation_from_forward(rotation[2]), rotation, atol=1e-6, rtol=0):
            raise ValueError(f"Expected an upright camera on {entry['id']}")
        sampled = owners[SAMPLE_INDEX::PATCH_SIZE, SAMPLE_INDEX::PATCH_SIZE].copy()
        unique = {block["id"]: block for block in visible.values()}
        centers = np.asarray([block["xyz_world"] for block in unique.values()], dtype=np.float64) + 0.5
        depths.extend((centers - camera["eye_world"]) @ rotation[2])
        material_ids.update(block["block_id"] for block in unique.values())
        intrinsics.append(camera["K"])
        preset = (receipt["angle_deg"], receipt["elevation_deg"])
        preset_rotations.setdefault(preset, camera["world_to_camera_rotation"])
        captures.append((rgb, sampled, visible, camera))

    intrinsic = np.median(intrinsics, axis=0)
    depth_offset = float(np.median(depths))
    materials = sorted(material_ids)
    pose_presets = [
        dict(angle_deg=angle, elevation_deg=elevation, rotation=preset_rotations[angle, elevation])
        for angle, elevation in sorted(preset_rotations)
    ]
    return captures, materials, intrinsic, depth_offset, pose_presets


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("root", "snapshot", "out"):
        parser.add_argument("--" + option, type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--shuffle-seed", type=int, default=17)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--track", action="store_true",
                        help="Record epoch losses and retain epoch 1 and midpoint weights.")
    args = parser.parse_args()
    if args.epochs < 1 or args.out.exists():
        parser.error("Use positive epochs and a fresh checkpoint path")
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    entries = json.loads(args.snapshot.read_text())["frames"]
    if not entries or len({e["id"] for e in entries}) != len(entries):
        raise ValueError("Expected distinct training frames")
    captures, materials, intrinsic, depth_offset, pose_presets = read_training_captures(args.root, entries)
    vocabulary = {name: index + 1 for index, name in enumerate(materials)}
    rays = patch_rays(SIZE, intrinsic)
    samples = []
    for rgb, sampled, visible, camera in captures:
        classes, geometry, owners = camera_targets(
            sampled, visible, camera, rays, vocabulary, depth_offset)
        forward = torch.tensor(camera["world_to_camera_rotation"][2], dtype=torch.float32)
        samples.append((native_rgb(rgb)[None], torch.from_numpy(classes),
                        torch.from_numpy(geometry), torch.from_numpy(owners), forward))
    del captures

    model = CameraRelativeReader(len(materials)).to(args.device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.003)
    shuffle = torch.Generator().manual_seed(args.shuffle_seed)
    checkpoint = dict(
        version=CHECKPOINT_VERSION, size=list(SIZE), materials=materials,
        snapshot=digest(args.snapshot), seed=args.seed, shuffle_seed=args.shuffle_seed,
        intrinsic=intrinsic.tolist(), depth_offset=depth_offset, pose_presets=pose_presets,
        pose_target="camera_forward_world_unit_vector",
        vote_target="patch_ray_lateral_block_offsets_and_forward_center_depth",
        patch_size=PATCH_SIZE, patch_label_pixel_offset=SAMPLE_INDEX,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    curve = []
    metrics = ("material_background_ce", "visible_camera_relative_smooth_l1",
               "owner_affinity_bce", "camera_forward_mse")
    for epoch in range(1, args.epochs + 1):
        totals = np.zeros(len(metrics))
        for index in torch.randperm(len(samples), generator=shuffle).tolist():
            rgb, classes, target_geometry, owners, target_forward = (
                tensor.to(args.device) for tensor in samples[index])
            logits, geometry, affinity, forward = model(rgb)
            visible = classes > 0
            losses = (
                F.cross_entropy(logits, classes[None]),
                F.smooth_l1_loss(geometry[0, :, visible], target_geometry[:, visible]),
                ownership_loss(affinity, owners),
                F.mse_loss(forward[0], target_forward),
            )
            optimizer.zero_grad()
            sum(losses).backward()
            optimizer.step()
            totals += [float(loss.detach()) for loss in losses]
        curve.append(dict(epoch=epoch, **dict(zip(metrics, (totals / len(samples)).tolist()))))
        if epoch == args.epochs or args.track and epoch in (1, args.epochs // 2):
            path = args.out if epoch == args.epochs else args.out.with_suffix(f".epoch-{epoch}.pt")
            torch.save(dict(**checkpoint, weights=model.state_dict(), epochs=epoch), path)
        if args.track:
            args.out.with_suffix(".curve.json").write_text(json.dumps(curve, indent=2))


if __name__ == "__main__":
    main()
