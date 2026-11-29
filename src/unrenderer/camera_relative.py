"""Camera-relative native votes and RGB-only upright camera estimation."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from .native import NativeReader, native_rgb


CHECKPOINT_VERSION = 4
PATCH_SIZE = 4
PATCH_SAMPLE_CENTER = 2.5


class CameraRelativeReader(NativeReader):
    def __init__(self, materials):
        super().__init__(materials)
        self.pose_head = nn.Sequential(nn.AdaptiveAvgPool2d((3, 3)), nn.Flatten(),
                                       nn.Linear(64 * 3 * 3, 3))

    def forward(self, rgb):
        # Use the native reader trunk and add pose readout before context upsampling.
        patches = F.pixel_unshuffle(rgb, PATCH_SIZE)
        h, w = patches.shape[-2:]
        y, x = torch.meshgrid(torch.linspace(-1, 1, h, device=rgb.device),
                              torch.linspace(-1, 1, w, device=rgb.device), indexing="ij")
        xy = torch.stack((x, y)).expand(len(rgb), -1, -1, -1)
        local = self.stem(torch.cat((patches, xy), 1))
        context = self.context(F.avg_pool2d(local, 4))
        forward = self.pose_head(context)
        context = F.interpolate(context, size=(h, w), mode="bilinear", align_corners=False)
        values = self.head(torch.cat((local, context), 1))
        return values[:, :-5], values[:, -5:-2], values[:, -2:], forward


def patch_rays(size, intrinsic):
    """Return unit-forward rays at the sampled native pixel centers."""
    width, height = size
    y, x = np.indices((height, width), dtype=np.float64)
    pixels = np.stack((PATCH_SIZE * x + PATCH_SAMPLE_CENTER,
                       PATCH_SIZE * y + PATCH_SAMPLE_CENTER, np.ones_like(x)), axis=-1)
    rays = pixels @ np.linalg.inv(intrinsic).T
    return rays[..., :2] / rays[..., 2:]


def rotation_from_forward(forward):
    """Recover world-to-camera right, down and forward axes with world Y up."""
    forward = np.asarray(forward, dtype=np.float64)
    length = np.linalg.norm(forward)
    if not np.isfinite(length) or length < 1e-8:
        raise ValueError("Expected a finite, nonzero camera-forward vector")
    forward = forward / length
    right = np.cross(forward, (0., 1., 0.))
    span = np.linalg.norm(right)
    if span < 1e-8:
        raise ValueError("An upright camera requires a nonvertical forward vector")
    right /= span
    down = np.cross(forward, right)
    return np.stack((right, down, forward))


def world_centers(votes, intrinsic, rotation):
    """Invert patch-relative lateral offsets and forward depth in world axes."""
    height, width, _ = votes.shape
    camera = np.array(votes, dtype=np.float64, copy=True)
    depth = camera[..., 2:]
    camera[..., :2] += patch_rays((width, height), intrinsic) * depth
    valid = np.isfinite(camera).all(axis=-1) & (camera[..., 2] > 0)
    camera[~valid] = np.nan
    return camera @ np.asarray(rotation)


def build_from_centers(centers, ids, confidence, materials):
    """Round with one shared foreground anchor and keep strongest evidence per point."""
    height, width = ids.shape
    valid = (ids > 0) & np.isfinite(confidence) & np.isfinite(centers).all(axis=-1)
    samples = np.argwhere(valid)
    blocks = {}
    if len(samples):
        visible_centers = centers[valid]
        anchor = visible_centers[confidence[valid].argmax()]
        points = np.rint(visible_centers - anchor).astype(np.int64)
        for (y, x), coordinates in zip(samples.tolist(), points.tolist(), strict=True):
            point = tuple(coordinates)
            material_score = float(confidence[y, x])
            if point not in blocks or material_score > blocks[point]["material_score"]:
                blocks[point] = dict(xyz=point, block_id=materials[int(ids[y, x]) - 1],
                                     evidence_xy=[x, y], material_score=material_score)
    return dict(version=1, evidence_size=[width, height], blocks=list(blocks.values()))


def load_reader(checkpoint):
    saved = torch.load(checkpoint, weights_only=True, map_location="cpu")
    if saved["version"] != CHECKPOINT_VERSION:
        raise ValueError("Expected a camera-relative reader checkpoint")
    model = CameraRelativeReader(len(saved["materials"]))
    model.load_state_dict(saved["weights"])
    return model.eval(), saved


@torch.inference_mode()
def predict_maps(rgb_path, model, saved):
    rgb = native_rgb(rgb_path)
    if (rgb.shape[-1], rgb.shape[-2]) != tuple(PATCH_SIZE * n for n in saved["size"]):
        raise ValueError("Native pilot checkpoint requires its original image dimensions")
    logits, geometry, _, forward = model(rgb[None])
    confidence, ids = logits[0].softmax(0).max(0)
    votes = geometry[0].permute(1, 2, 0).numpy().copy()
    votes[..., 2] += saved["depth_offset"]
    rotation = rotation_from_forward(forward[0].numpy())
    return dict(ids=ids.numpy(), confidence=confidence.numpy(), votes=votes,
                rotation=rotation, forward=rotation[2])


def predict(rgb_path, checkpoint):
    model, saved = load_reader(checkpoint)
    maps = predict_maps(rgb_path, model, saved)
    centers = world_centers(maps["votes"], saved["intrinsic"], maps["rotation"])
    return build_from_centers(centers, maps["ids"], maps["confidence"], saved["materials"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("image", "checkpoint", "out"):
        parser.add_argument("--" + option, type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    build = predict(args.image, args.checkpoint)
    with args.out.open("x", encoding="utf-8") as output:
        json.dump(build, output)
        output.write("\n")


if __name__ == "__main__":
    main()
