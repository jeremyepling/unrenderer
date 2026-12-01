"""Project and rank neighboring cells using only pixels and an input grid."""

import numpy as np


UNIT = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], dtype=float)
RADIUS = 3
KEEP = 16
OFFSETS = sorted(
    ((x, y) for x in range(-RADIUS, RADIUS + 1) for y in range(-RADIUS, RADIUS + 1)
     if (x, y) != (0, 0)),
    key=lambda xy: (max(map(abs, xy)), abs(xy[0]) + abs(xy[1]), xy),
)
EDGE_POSITIONS = np.linspace(.12, .88, 8)


def project(matrix, xy):
    points = np.asarray(xy) @ matrix[:, :2].T + matrix[:, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        return points[..., :2] / points[..., 2, None]


def homography(src, dst):
    basis = np.c_[src, np.ones(4)]
    system = np.zeros((8, 8))
    system[:4, :3] = basis
    system[4:, 3:6] = basis
    system[:4, 6:] = -dst[:, 0, None] * src
    system[4:, 6:] = -dst[:, 1, None] * src
    return np.r_[np.linalg.solve(system, dst.T.ravel()), 1].reshape(3, 3)


def translate(offset):
    matrix = np.eye(3)
    matrix[:2, 2] = offset
    return matrix


def area(quad):
    x, y = quad.T
    return abs(x @ np.roll(y, -1) - y @ np.roll(x, -1)) / 2


def valid_quad(quad):
    if quad.shape != (4, 2) or not np.isfinite(quad).all():
        return False
    sides = np.roll(quad, -1, axis=0) - quad
    following = np.roll(sides, -1, axis=0)
    turns = sides[:, 0] * following[:, 1] - sides[:, 1] * following[:, 0]
    return bool(((turns > 1e-8).all() or (turns < -1e-8).all()) and area(quad) > 1)


def edge_pairs():
    """Sample seam contrast and interior contrast at equal UV intervals."""
    pairs = []
    for axis in (0, 1):
        for side in (0, 1):
            boundary = np.c_[EDGE_POSITIONS, np.full(len(EDGE_POSITIONS), side)]
            sign = 1 if side == 0 else -1
            step = np.array([0, .045 * sign])
            points = np.array([boundary - step, boundary + step,
                               boundary + 2 * step, boundary + 4 * step])
            pairs.append(points[..., ::-1] if axis == 0 else points)
    return np.array(pairs)


EDGE_PAIRS = edge_pairs()


def image_score(rgb, grid, offset):
    height, width = rgb.shape[:2]
    xy = project(grid, EDGE_PAIRS + offset)
    keep = np.isfinite(xy).all(axis=-1) & (xy >= 0).all(axis=-1) & (xy < [width, height]).all(axis=-1)
    positions = np.floor(np.where(keep[..., None], xy, 0)).astype(int)
    color = rgb[positions[..., 1], positions[..., 0]].astype(float)
    cross = np.abs(color[:, 0] - color[:, 1]).mean(axis=-1)
    inner = np.abs(color[:, 2] - color[:, 3]).mean(axis=-1)
    good_pairs = keep.all(axis=1)
    if good_pairs.sum() < 8:
        return 0.0
    return float(np.mean((cross - inner)[good_pairs]))


def propose(rgb, grid, offsets=OFFSETS):
    """Offer one geometrically valid quad per slot, then keep at most KEEP."""
    height, width = rgb.shape[:2]
    rows = []
    anchor_sign = np.sign(grid[2] @ [.5, .5, 1.])
    for offset in offsets:
        points = UNIT + offset
        w = points @ grid[2, :2] + grid[2, 2]
        quad = project(grid, points)
        center = project(grid, np.asarray(offset) + .5)
        if not (w * anchor_sign > 1e-8).all() or not valid_quad(quad):
            rows.append(dict(offset=offset, status="invalid_projection"))
        elif not (np.isfinite(center).all() and (center >= 0).all() and (center < [width, height]).all()):
            rows.append(dict(offset=offset, status="center_outside_image"))
        else:
            rows.append(dict(offset=offset, status="valid", quad=quad.tolist(),
                             rgb_score=image_score(rgb, grid, offset), kept=False))
    valid = [row for row in rows if row["status"] == "valid"]
    ranked = sorted(valid, key=lambda row: -row["rgb_score"])
    for row in ranked[:KEEP]:
        row["kept"] = True
    return rows


def anchor_grids(quad):
    exact = homography(UNIT, quad)
    scale = np.diag([.9, .9, 1.])
    small = translate([.5, .5]) @ scale @ translate([-.5, -.5])
    changed = UNIT.copy()
    changed[2] += [.035, -.035]
    half = translate([0., .25]) @ np.diag([1., .5, 1.])
    return {
        "exact_unit_quad": exact,
        "scale_90_percent": exact @ small,
        "phase_20_percent": exact @ translate([.2, -.2]),
        "corner_3_5_percent": homography(UNIT, project(exact, changed)),
        "half_height_pseudo_face": exact @ half,
    }
