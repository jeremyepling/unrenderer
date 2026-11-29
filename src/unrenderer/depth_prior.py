"""Matched pointwise metric depth corrections using frozen RGB and optional V1 evidence."""

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from .camera_relative import PATCH_SIZE


HEAD_VERSION = 1
MODES = ("rgb_control", "rgb_v1_prior")
FEATURE_NAMES = (
    "patch_red", "patch_green", "patch_blue", "rgb_lateral_x", "rgb_lateral_y", "rgb_depth",
    "rgb_center_ray_x", "rgb_center_ray_y", "foreground_confidence", "rgb_forward_x", "rgb_forward_y",
    "rgb_forward_z", "train_calibrated_v1_depth",
)
HIDDEN_WIDTH = 16
DEPTH_SCALE_BLOCKS = 8.0
MIN_DEPTH_BLOCKS = 1.0


class DepthResidual(nn.Sequential):
    def __init__(self):
        super().__init__(nn.Linear(len(FEATURE_NAMES), HIDDEN_WIDTH), nn.ReLU(), nn.Linear(HIDDEN_WIDTH, 1))
        nn.init.zeros_(self[-1].weight)
        nn.init.zeros_(self[-1].bias)


def depth_features(rgb, votes, center_ray, confidence, rotation, raw_inverse, saved):
    """Construct source-only features at the native evidence grid. Layout is HWC."""
    rgb_shape = (3, PATCH_SIZE * votes.shape[0], PATCH_SIZE * votes.shape[1])
    if tuple(rgb.shape) != rgb_shape or raw_inverse.shape != votes.shape[:2]:
        raise ValueError("RGB, V1 inverse depth, and camera evidence use different grids")
    patch_rgb = F.avg_pool2d(rgb, PATCH_SIZE).permute(1, 2, 0).cpu().numpy()
    offset = saved["depth_offset"]
    slope, intercept = saved["calibration"]["global_affine"]
    near, far = saved["calibration"]["clip_depth_blocks"]
    metric_prior = 1 / np.clip(slope * raw_inverse + intercept, 1 / far, 1 / near)
    channels = (
        2 * patch_rgb - 1,
        votes[..., :2] / 2,
        (votes[..., 2:3] - offset) / DEPTH_SCALE_BLOCKS,
        2 * center_ray,
        confidence[..., None],
        np.broadcast_to(rotation[2], (*votes.shape[:2], 3)),
        (metric_prior[..., None] - offset) / DEPTH_SCALE_BLOCKS,
    )
    return torch.from_numpy(np.concatenate(channels, axis=-1, dtype=np.float32))


def head_input(features, mode):
    if mode == "rgb_control":
        return torch.cat((features[..., :-1], torch.zeros_like(features[..., -1:])), dim=-1)
    if mode == "rgb_v1_prior":
        return features
    raise ValueError(f"Unknown depth-head arm: {mode}")


def corrected_depth(head, features, base_depth):
    return (base_depth + head(features).squeeze(-1)).clamp_min(MIN_DEPTH_BLOCKS)


@torch.inference_mode()
def predict_head_depths(heads, features, base_depth, valid):
    result = {}
    selected = features[valid]
    base = torch.as_tensor(base_depth[valid], dtype=features.dtype, device=features.device)
    for mode, head in heads.items():
        depth = base_depth.copy()
        depth[valid] = corrected_depth(head, head_input(selected, mode), base).cpu().numpy()
        result[mode] = depth
    return result


def load_depth_heads(path):
    saved = torch.load(path, weights_only=True, map_location="cpu")
    architecture = (saved["version"], saved["kind"], saved["feature_names"], saved["hidden_width"])
    if architecture != (HEAD_VERSION, "depth_prior_residual", list(FEATURE_NAMES), HIDDEN_WIDTH):
        raise ValueError("Unsupported depth-prior checkpoint architecture")
    if saved["weights"].keys() != set(MODES):
        raise ValueError("Expected both matched depth-prior arms")
    heads = {mode: DepthResidual().eval() for mode in MODES}
    for mode, head in heads.items():
        head.load_state_dict(saved["weights"][mode])
    return heads, saved
