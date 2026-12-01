"""Test exposed silhouette gaps inside a source-projected block envelope."""

import numpy as np


GRID = 12  # The existing atlas matcher samples a 12 x 12 face.
MIN_SIDE_PIXELS = 16
MIN_ATLAS_SUPPORT = 24
FOREGROUND_CONFIDENCE = .80
BACKGROUND_CONFIDENCE = .95
HARD_STRENGTH = .80
SOFT_STRENGTH = .65
SOFT_WEIGHT = .25
TIE_ATOL = 1e-6
ARMS = ("unrestricted", "hard", "soft")

q = (np.arange(GRID) + .50) / GRID
U, V = np.meshgrid(q, q)
PARTIAL_MASKS = (U < .5, U >= .5, V < .5, V >= .5,
                 (U >= .25) & (U < .75), (V >= .25) & (V < .75))
UV = np.stack((U.ravel(), V.ravel()), axis=-1)
CORNERS = np.array([[0., 0.], [1., 0.], [1., 1.], [0., 1.]])


def face_samples(world, rotation, intrinsic, axis):
    """Project the camera-facing unit face of every predicted center."""
    sign = np.where(world[:, axis] >= 0, -1, 1)
    tangents = [dim for dim in range(3) if dim != axis]
    points = np.broadcast_to(world[:, None, :], (len(world), len(UV) + 4, 3)).copy()
    points[..., axis] += .5 * sign[:, None]
    points[..., tangents] += np.concatenate((UV, CORNERS)) - .5
    camera = points @ rotation.T
    pixels = camera @ intrinsic.T
    with np.errstate(divide="ignore", invalid="ignore"):
        xy = pixels[..., :2] / pixels[..., 2:]
    corners = xy[:, -4:]
    minimum_side = np.linalg.norm(np.roll(corners, -1, axis=1) - corners, axis=-1).min(axis=1)
    # Projection of a grazing face can have long edges in both dimensions but very little area.
    edge = corners[:, 1] - corners[:, 0]
    cross = corners[:, 3] - corners[:, 0]
    area = np.abs(edge[:, 0] * cross[:, 1] - edge[:, 1] * cross[:, 0])
    usable = ((np.abs(world[:, axis]) > .5) & (camera[..., 2] > 0).all(1) & np.isfinite(xy).all(axis=(1, 2))
              & (minimum_side >= MIN_SIDE_PIXELS) & (area >= MIN_SIDE_PIXELS**2))
    return xy[:, :-4], usable


def face_strength(own, background):
    """Missing, overlapping and off-image samples leave both hypotheses open."""
    own = own.reshape(GRID, GRID)
    background = background.reshape(GRID, GRID)
    full = float(own.mean()) if background.mean() <= .03 else 0.
    partial = 0.
    for shape in PARTIAL_MASKS:
        # A solid strip of classified background is evidence. Lack of own votes is not.
        if own[~shape].mean() <= .10 and background[shape].mean() <= .10:
            partial = max(partial, min(float(own[shape].mean()), float(background[~shape].mean())))
    return full, partial


def classify(signals):
    # Two independently projected perpendicular faces are required for the full cue.
    strengths = sorted((full for full, _ in signals), reverse=True)
    full = strengths[1] if len(strengths) >= 2 else 0.
    partial = max((partial for _, partial in signals), default=0.)
    if full >= SOFT_STRENGTH and partial >= SOFT_STRENGTH:
        return "conflict", 0., full, partial
    if full >= SOFT_STRENGTH:
        return "full", full, full, partial
    if partial >= SOFT_STRENGTH:
        return "partial", partial, full, partial
    return "unknown", 0., full, partial


def rank(costs, geometry, cue, strength):
    """Return three winners, the hard-excluded shape type and each arm's top-ID tie set."""
    hard = costs
    soft = costs
    excluded = None
    if cue in ("full", "partial"):
        opposite = "partial" if cue == "full" else "full"
        incompatible = geometry == opposite
        if strength >= HARD_STRENGTH:
            hard = np.where(incompatible, np.inf, costs)
            excluded = opposite
        # Use a local material-cost scale so the soft weight can transfer across variable crops.
        closest = float(costs.min())
        scale = float(np.partition(costs, 11)[11]) - closest
        soft = costs + incompatible * (SOFT_WEIGHT * strength * max(scale, TIE_ATOL))
    variants = (costs, hard, soft)
    winners = [int(scores.argmin()) for scores in variants]
    ties = [np.flatnonzero(scores <= scores[winner] + TIE_ATOL).tolist()
            for scores, winner in zip(variants, winners, strict=True)]
    return winners, excluded, ties
