"""Apply one certified chart's scale globally or on its witnessed source support."""

from hashlib import sha256

import numpy as np

import ruler_pattern as pattern
from evaluation.front100_ruler_multiplier import metric_multiplier
from evaluation.pretrained_normal_audit import STRIDE
from evaluation.texture_metric_scale import SAMPLE_PIXEL_CENTER


LOCAL = "abstention_local_multiplier"
GLOBAL = "abstention_global_multiplier"
ARMS = (LOCAL, GLOBAL)
SHIFT_REASON = "ruler shift exceeds the predeclared inverse-depth bound"
MIN_ANCHORS = 12
MIN_PATCHES = 64
MIN_MULTIPLIER = .5
MAX_MULTIPLIER = 2.
CELL_INSET = .12


def witnessed_mask(chart, anchors, intrinsic, raw, valid, slope, intercept, mad):
    y, x = np.indices(raw.shape, dtype=np.float64)
    pixels = np.stack((x, y), axis=-1) * STRIDE + SAMPLE_PIXEL_CENTER
    h = np.asarray(chart["H"], dtype=np.float64)
    uv = pattern.project(pixels, np.linalg.inv(h))
    chart_uv = np.asarray([anchor["uv"] for anchor in anchors])
    low, high = np.min(chart_uv, axis=0), np.max(chart_uv, axis=0)
    in_bounds = (np.isfinite(uv) & (uv >= low) & (uv < high + 1)).all(axis=-1)
    safe_uv = np.where(in_bounds[..., None], uv, low)
    ij = np.floor(safe_uv).astype(int)
    fractions = safe_uv - ij
    inset = ((fractions >= CELL_INSET) & (fractions <= 1 - CELL_INSET)).all(axis=-1)
    stride = int(high[0] - low[0]) + 1
    ids = (ij[..., 0] - low[0]) + stride * (ij[..., 1] - low[1])
    anchor_ids = (chart_uv[:, 0] - low[0]) + stride * (chart_uv[:, 1] - low[1])
    witnessed = np.isin(ids, anchor_ids)

    matrix = np.linalg.solve(intrinsic, h)
    lengths = np.linalg.norm(matrix[:, :2], axis=0)
    outward = np.asarray(chart["normal_camera"], dtype=np.float64)
    outward /= np.linalg.norm(outward)
    sign = np.sign(np.median((chart_uv + .5) @ h[2, :2] + h[2, 2]))
    depth = ((safe_uv @ matrix[2, :2] + matrix[2, 2]) * sign / lengths.mean()) - .5 * outward[2]
    with np.errstate(divide="ignore", invalid="ignore"):
        residual = 1 / depth - slope * raw - intercept
    range_inverse = min(.012, max(.004, 3 * mad))
    return valid & in_bounds & inset & witnessed & (depth > 0) & (np.abs(residual) <= range_inverse), range_inverse


def depths_from_chart(charts, fits, incumbent, old_multiplier, affine, raw, valid, intrinsic, calibration):
    """Keep the original multiplier whenever this narrowly scoped check abstains."""
    unchanged = {arm: old_multiplier for arm in ARMS}
    empty = np.zeros_like(valid)
    if incumbent["reason"] != SHIFT_REASON:
        return unchanged, empty, dict(applied=False, reason="incumbent did not hit the global shift bound")
    candidates = {chart["id"]: chart for chart, fit in zip(charts, fits, strict=True) if fit["reason"] == "verified"}
    ranking = []
    for diagnostic in incumbent["charts"]:
        name = diagnostic["id"]
        if name not in candidates or name not in incumbent["eligible_chart_ids"]:
            continue
        anchors = [anchor for anchor in incumbent["anchors"] if anchor["chart_id"] == name]
        if len(anchors) >= MIN_ANCHORS:
            ranking.append((-len(anchors), diagnostic["intercept_mad"], name, diagnostic, anchors))
    if not ranking:
        return unchanged, empty, dict(applied=False, reason="no verified chart with enough old metric witnesses")
    minus_size, mad, name, diagnostic, anchors = min(ranking, key=lambda row: row[:3])
    slope, intercept = calibration["global_affine"]
    active = dict(applied=True, anchors=anchors, eligible_chart_ids=[name])
    scaled, metrics = metric_multiplier(affine, valid, slope, intercept, calibration["clip_depth_blocks"], active)
    selected = dict(chart=name, anchors=-minus_size, multiplier=metrics["multiplier"],
                    inverse_intercept=diagnostic["intercept"], inverse_intercept_mad=mad)
    if not MIN_MULTIPLIER <= metrics["multiplier"] <= MAX_MULTIPLIER:
        return unchanged, empty, dict(**selected, applied=False, reason="selected multiplier is outside 0.5 to 2")
    mask, tolerance = witnessed_mask(candidates[name], anchors, intrinsic, raw, valid, slope, diagnostic["intercept"], mad)
    count = int(mask.sum())
    coverage = dict(patches=count, valid_patches=int(valid.sum()), inverse_residual_tolerance=tolerance)
    if count < MIN_PATCHES:
        return unchanged, empty, dict(**selected, **coverage, applied=False, reason="too little local source support")
    local = np.where(mask, scaled, old_multiplier)
    return {LOCAL: local, GLOBAL: scaled}, mask, dict(**selected, **coverage, applied=True, reason="selected",
                                                      mask_sha256=sha256(np.packbits(mask).tobytes()).hexdigest())
