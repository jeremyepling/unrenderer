"""Reference-only selection and native first-hit grading for anchor trials."""

from collections import Counter

import numpy as np

from proposals import OFFSETS, UNIT, area, homography, project, valid_quad


MIN_VISIBLE = 16


def raster(owners, quad):
    height, width = owners.shape
    lower = np.maximum(np.floor(quad.min(axis=0)), 0).astype(int)
    upper = np.minimum(np.ceil(quad.max(axis=0)), [width, height]).astype(int)
    if (lower >= upper).any():
        return np.empty(0, dtype=owners.dtype)
    x0, y0 = lower
    x1, y1 = upper
    y, x = np.ogrid[y0:y1, x0:x1]
    inside = np.ones((y1 - y0, x1 - x0), dtype=bool)
    winding = np.sign(np.linalg.det(np.stack([quad[1] - quad[0], quad[2] - quad[1]])))
    for start, end in zip(quad, np.roll(quad, -1, axis=0), strict=True):
        dx, dy = end - start
        inside &= winding * (dx * (y + .5 - start[1]) - dy * (x + .5 - start[0])) >= 0
    return owners[y0:y1, x0:x1][inside]


def orders(corners):
    return [np.roll(order, index, axis=0) for order in (corners, corners[::-1]) for index in range(4)]


def compare_corners(quad, target):
    unit = project(homography(target, UNIT), quad)
    if not np.isfinite(unit).all():
        return None
    return min(float(np.sqrt(((unit - order) ** 2).sum(axis=1).mean())) for order in orders(UNIT))


def align(reference, source):
    """Preserve the archived chart's axis ordering, without requiring its scale or phase."""
    def normalized(quad):
        centered = quad - quad.mean(axis=0)
        return centered / np.linalg.norm(centered)

    basis = normalized(source)
    return min(orders(reference), key=lambda quad: np.square(basis - normalized(quad)).sum())


def is_complete(face, min_side):
    if not all(face["corner_visible"]):
        return False
    xy = np.asarray(face["corners_px"])
    sides = np.linalg.norm(np.roll(xy, -1, axis=0) - xy, axis=1)
    return valid_quad(xy) and sides.min() >= min_side and face["visible_pixels"] >= .9 * area(xy)


def select_anchor(source, owners, faces, blocks):
    ranked = []
    for cell in source:
        quad = cell["quad"]
        x, y = cell["native_anchor_xy"]
        face = faces.get(int(owners[y, x]))
        if (face is None or blocks[face["block"]]["geometry_kind"] != "full_cube"
                or not is_complete(face, 12) or not valid_quad(quad)):
            continue
        ref = np.array(face["corners_px"], dtype=float)
        pixels = raster(owners, quad)
        count = int((pixels == face["id"]).sum())
        coverage = count / face["visible_pixels"]
        purity = count / len(pixels) if len(pixels) else 0.
        ratio = area(quad) / area(ref)
        rms = compare_corners(quad, ref)
        if .0 < ratio < .5 and coverage < .5 and purity >= .75:
            stratum = "undersized"
            priority = 0
        elif coverage >= .85 and purity >= .85 and rms is not None and rms <= .15:
            stratum = "good"
            priority = 1
        else:
            stratum = "intermediate"
            priority = 2
        ranked.append((priority, cell["selection_sha256"], cell, face, stratum,
                       dict(visible_coverage=coverage, ownership=purity, area_ratio=ratio, uv_rms=rms)))
    if not ranked:
        return None
    _, _, cell, face, stratum, metrics = min(ranked, key=lambda choice: choice[:2])
    return cell, face, stratum, metrics


def plane(face):
    normal = np.asarray(face["normal_world"])
    return tuple(normal), round(float(normal @ face["corners_world"][0]), 5)


def reference_neighbors(anchor, aligned, faces, blocks):
    """Map photographed full-cube neighbors to their world grid slots for grading."""
    native = np.asarray(anchor["corners_px"])
    indices = np.argmin(np.linalg.norm(aligned[:, None] - native[None], axis=2), axis=1)
    xyz = np.asarray(anchor["corners_world"])[indices]
    axes = np.stack([xyz[1] - xyz[0], xyz[3] - xyz[0]])
    targets = grid_reference(anchor, axes, faces)
    cubes = {offset: [fid for fid in ids if blocks[faces[fid]["block"]]["geometry_kind"] == "full_cube"]
             for offset, ids in targets.items()}
    if any(len(ids) > 1 for ids in cubes.values()):
        raise ValueError("More than one labeled full-cube face at a grid offset")
    return {offset: ids[0] for offset, ids in cubes.items() if ids}


def grid_reference(anchor, axes, faces):
    """List visible, coplanar face pieces in nominal neighboring owner blocks."""
    anchor_plane = plane(anchor)
    targets = {}
    for face in faces.values():
        if (face["block"] == anchor["block"] or face["visible_pixels"] < MIN_VISIBLE
                or plane(face) != anchor_plane):
            continue
        offset = (np.asarray(face["xyz_world"]) - anchor["xyz_world"]) @ axes.T
        offset = tuple(int(round(value)) for value in offset)
        if offset in OFFSETS:
            targets.setdefault(offset, []).append(face["id"])
    return targets


def center_kind(owner, anchor, faces, blocks):
    if owner == 0:
        return "background"
    if owner == anchor["id"]:
        return "supplied_anchor"
    face = faces[owner]
    if plane(face) == plane(anchor):
        category = "unit" if blocks[face["block"]]["geometry_kind"] == "full_cube" else "partial"
        return "same_plane_" + category
    if plane(face)[0] == plane(anchor)[0]:
        return "parallel_other_depth"
    return "other_orientation"


def grade(rows, owners, anchor, targets, faces, blocks, partial_ids=()):
    target_ids = set(targets.values())
    partial_ids = set(partial_ids)
    classified = {0: "background"}
    for face in faces.values():
        classified[face["id"]] = center_kind(face["id"], anchor, faces, blocks)
    for row in rows:
        offset = tuple(row["offset"])
        row["intended_face"] = targets.get(offset)
        if row["status"] != "valid":
            continue
        quad = np.asarray(row["quad"])
        x, y = np.floor(project(homography(UNIT, quad), [.5, .5])).astype(int)
        owner = int(owners[y, x])
        row["center_class"] = classified[owner]
        row["center_owner"] = owner
        pixels = raster(owners, quad)
        ids, counts = np.unique(pixels, return_counts=True)
        counts_by_owner = {int(key): int(value) for key, value in zip(ids, counts, strict=True)}
        categories = Counter()
        for fid, count in counts_by_owner.items():
            categories[classified[fid]] += count
        row["pixel_classes"] = dict(categories)
        if owner and faces[owner]["block"] == anchor["block"]:
            continue
        for fid in partial_ids & counts_by_owner.keys():
            count = counts_by_owner[fid]
            coverage = count / faces[fid]["visible_pixels"]
            purity = count / len(pixels)
            if coverage >= .80:
                row.setdefault("covered_partial_faces", []).append(dict(id=fid, coverage=coverage,
                                                                         ownership=purity))
        candidates = target_ids & counts_by_owner.keys()
        if not candidates:
            continue
        fid = max(candidates, key=lambda fid: (counts_by_owner[fid], -fid))
        visible = faces[fid]["visible_pixels"]
        reference = np.asarray(faces[fid]["corners_px"])
        count = counts_by_owner[fid]
        coverage = count / visible
        purity = count / len(pixels)
        uv_rms = compare_corners(quad, reference) if valid_quad(reference) else None
        row.update(matched_face=fid, visible_coverage=coverage, ownership=purity,
                   area_ratio=area(quad) / area(reference) if valid_quad(reference) else None,
                   uv_rms=uv_rms, unique_qualified=(visible >= MIN_VISIBLE and coverage >= .80
                       and purity >= .80 and uv_rms is not None and uv_rms <= .20))
    return rows
