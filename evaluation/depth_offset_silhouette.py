"""Rank scalar depth candidates by exact cube silhouettes on complementary source patches."""

import argparse
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from time import perf_counter

import numpy as np


BAND_RADIUS = 2
TILE_SIZE = 16
CORNERS = np.array(list(product((-.5, .5), repeat=3)))


def boundary_band(mask):
    """Foreground/background transition within a two-patch Chebyshev radius, inside the image."""
    padded = np.pad(mask, BAND_RADIUS, mode="edge")
    windows = np.lib.stride_tricks.sliding_window_view(padded, (2 * BAND_RADIUS + 1,) * 2)
    return windows.any(axis=(-2, -1)) & ~windows.all(axis=(-2, -1))


def query_tiles(base_rays, rotation, eligible):
    height, width = eligible.shape
    for y in range(0, height, TILE_SIZE):
        for x in range(0, width, TILE_SIZE):
            row, col = np.nonzero(eligible[y:y + TILE_SIZE, x:x + TILE_SIZE])
            if not len(row):
                continue
            row, col = row + y, col + x
            camera_xy = base_rays[row, col]
            world = np.column_stack((camera_xy, np.ones(len(row)))) @ rotation
            yield row, col, camera_xy.min(axis=0), camera_xy.max(axis=0), world


def intersections(directions, centers):
    """Positive-ray slab intersections, including grazing hits and parallel rays."""
    parallel = directions == 0
    reciprocal = np.divide(1., directions, out=np.zeros_like(directions), where=~parallel)
    near = np.zeros((len(directions), len(centers)))
    far = np.full_like(near, np.inf)
    for axis in range(3):
        lo = centers[None, :, axis] - .5
        hi = centers[None, :, axis] + .5
        inv = reciprocal[:, None, axis]
        a, b = lo * inv, hi * inv
        near = np.maximum(near, np.where(parallel[:, None, axis], -np.inf, np.minimum(a, b)))
        far = np.minimum(far, np.where(parallel[:, None, axis],
                                       np.where((lo <= 0) & (hi >= 0), np.inf, -np.inf), np.maximum(a, b)))
    return (far >= near).any(axis=1)


def cube_union(centers, rotation, tiles, shape):
    """Projected corners only cull candidates. Each retained query uses the exact unit box."""
    result = np.zeros(shape, dtype=bool)
    if not len(centers):
        return result
    camera = (centers[:, None, :] + CORNERS) @ rotation.T
    in_front = camera[:, :, 2].max(axis=1) > 0
    centers, camera = centers[in_front], camera[in_front]
    lo = np.full((len(centers), 2), -np.inf)
    hi = np.full_like(lo, np.inf)
    visible = (camera[:, :, 2] > 0).all(axis=1)
    projected = camera[visible, :, :2] / camera[visible, :, 2:]
    lo[visible] = np.nextafter(projected.min(axis=1), -np.inf)
    hi[visible] = np.nextafter(projected.max(axis=1), np.inf)
    for row, col, tile_lo, tile_hi, directions in tiles:
        relevant = ((lo <= tile_hi) & (hi >= tile_lo)).all(axis=1)
        if relevant.any():
            result[row, col] = intersections(directions, centers[relevant])
    return result


def scores_from_fields(base_rays, center_rays, rotation, depth, foreground, confidence, offsets):
    """Offsets must be the already-applied image-wide scalar offsets, including a zero control."""
    mask = np.asarray(foreground, dtype=bool)
    shape = mask.shape
    if (len(shape) != 2 or base_rays.shape != (*shape, 2) or center_rays.shape != base_rays.shape
            or rotation.shape != (3, 3) or depth.shape != shape or confidence.shape != shape
            or not np.isfinite(base_rays).all() or not np.isfinite(center_rays[mask]).all()
            or not np.isfinite(confidence[mask]).all() or not np.isfinite(depth[mask]).all()
            or not np.allclose(rotation @ rotation.T, np.eye(3), atol=1e-6)):
        raise ValueError("Expected compatible native source fields and an orthonormal rotation")
    offsets = list(map(float, offsets))
    if 0. not in offsets or not np.isfinite(offsets).all():
        raise ValueError("Expected finite applied offsets including the affine control")
    if mask.any() and float(depth[mask].min()) + min(offsets) <= 0:
        raise ValueError("Use the same positive-depth offset bound as the candidate decoder")
    band = boundary_band(mask)
    parity = np.indices(shape).sum(axis=0) % 2
    splits = []
    scores = [[] for _ in offsets]
    for source_parity in (0, 1):
        source = mask & (parity == source_parity)
        eligible = band & (parity != source_parity)
        positive, negative = int((eligible & mask).sum()), int((eligible & ~mask).sum())
        split = dict(source_parity=source_parity, generating_patches=int(source.sum()),
                     foreground_queries=positive, background_queries=negative)
        splits.append(split)
        if not (source.any() and positive and negative):
            continue
        tiles = list(query_tiles(base_rays, rotation, eligible))
        anchor_index = int(confidence[source].argmax())
        split["anchor_yx"] = np.argwhere(source)[anchor_index].tolist()
        directions = np.column_stack((center_rays[source], np.ones(source.sum())))
        for delta, observations in zip(offsets, scores, strict=True):
            centers = (directions * (depth[source] + delta)[:, None]) @ rotation
            anchor = centers[anchor_index]
            cubes = anchor + np.unique(np.rint(centers - anchor).astype(np.int64), axis=0)
            hits = cube_union(cubes, rotation, tiles, shape)
            tp = int((eligible & mask & hits).sum())
            tn = int((eligible & ~mask & ~hits).sum())
            observations.append(dict(source_parity=source_parity, cubes=len(cubes), tp=tp, tn=tn,
                                     balanced_accuracy=.5 * (tp / positive + tn / negative)))
    ranked = [float(np.mean([split["balanced_accuracy"] for split in obs])) if len(obs) == 2 else None
              for obs in scores]
    selected = offsets.index(0.)
    if all(score is not None for score in ranked):
        # Prefer the affine control on a tie, then the smallest magnitude correction.
        selected = max(range(len(offsets)), key=lambda i: (ranked[i], -abs(offsets[i]), -i))
    return dict(splits=splits, boundary_band_sha256=sha256(band.tobytes()).hexdigest(),
                source_mask_sha256=sha256(mask.tobytes()).hexdigest(), selected_index=selected,
                selected_offset=offsets[selected], candidates=[
                    dict(applied_offset=delta, score=score, splits=obs)
                    for delta, score, obs in zip(offsets, ranked, scores, strict=True)])


def self_test():
    yy, xx = np.indices((19, 21))
    rays = np.stack(((xx - 10) * .025, (yy - 9) * .025), axis=-1)
    rot = np.eye(3)
    mask = np.ones(xx.shape, bool)
    tiles = list(query_tiles(rays, rot, mask))
    box = np.array([[0., 0., 5.]])
    silhouette = cube_union(box, rot, tiles, mask.shape)
    np.testing.assert_array_equal(silhouette, (np.abs(rays) <= .5 / 4.5).all(axis=2))
    # Every foreground patch depicts this one box. Held-out rays are camera rays,
    # while all generating patches predict the same owning center.
    result = scores_from_fields(rays, np.zeros_like(rays), rot, np.full(mask.shape, 5.),
                                silhouette, np.ones(mask.shape), [0., -2., 3.])
    assert result["selected_offset"] == 0. and result["candidates"][0]["score"] == 1.
    assert all(row["score"] < 1 for row in result["candidates"][1:])
    for split in result["splits"]:
        assert sum(split["anchor_yx"]) % 2 == split["source_parity"]
    empty = scores_from_fields(rays, rays, rot, np.ones(mask.shape), ~mask, np.ones(mask.shape), [1., 0.])
    assert empty["selected_index"] == 1 and empty["candidates"][0]["score"] is None
    # Verify tile culling against brute force for a rotated camera and a near-plane crossing cube.
    angle = .41
    rot = np.array([[np.cos(angle), 0, -np.sin(angle)], [0, 1, 0], [np.sin(angle), 0, np.cos(angle)]])
    boxes = np.array([[.9, 0., .32], [1., .1, 4.], [-1.7, -.8, 6.], [-3., 0., -6.]])
    dirs = np.column_stack((rays.reshape(-1, 2), np.ones(mask.size))) @ rot
    np.testing.assert_array_equal(cube_union(boxes, rot, list(query_tiles(rays, rot, mask)), mask.shape),
                                  intersections(dirs, boxes).reshape(mask.shape))


def source_receipt(args):
    import torch
    from evaluation.calibrated_depth_pilot import BASELINE_SHA256, CAMERA_SHA256, check_hash
    from evaluation.calibrated_depth_support import CALIBRATION_SHA256, read_development_depth
    from evaluation.camera_relative_pilot import DEVELOPMENT_SHA256, TRAIN_SHA256, cohort, common_checkpoint_settings
    from evaluation.depth_offset_headroom import MEDIAN_ARCHIVE_SHA, OFFSET_LEVELS
    from evaluation.depth_prior_pilot import SECONDARY_CACHE_SHA256, secondary_depth
    from evaluation.pretrained_depth_global_shift import get_maps, shifted_field
    from evaluation.secondary_depth_check import SECONDARY_SHA256
    from training.dataset import digest
    from unrenderer.camera_relative import load_reader, patch_rays
    from unrenderer.native import NativeReader

    started = perf_counter()
    torch.set_num_threads(1)
    prior = args.camera_run
    calibration = prior / "calibrated-depth.json"
    archive = Path("experiments/pretrained-depth-prior/depth-global-shift.json")
    hashes = {key: check_hash(path, expected) for key, path, expected in (
        ("bounds_archive", archive, MEDIAN_ARCHIVE_SHA), ("calibration", calibration, CALIBRATION_SHA256),
        ("native_reader", prior / "baseline.pt", BASELINE_SHA256), ("camera_reader", prior / "camera.pt", CAMERA_SHA256))}
    frozen = json.loads(calibration.read_text(encoding="utf-8"))
    bounds = json.loads(archive.read_text(encoding="utf-8"))["fit"]["source_target_shift_bounds_blocks"]
    grid = {f"offset_{i:02}": delta for i, delta in enumerate((*OFFSET_LEVELS, *bounds))}
    weights = torch.load(prior / "baseline.pt", map_location="cpu", weights_only=True)
    reader, saved = load_reader(prior / "camera.pt")
    common_checkpoint_settings(weights, saved, TRAIN_SHA256)
    model = NativeReader(len(weights["materials"])).eval()
    model.load_state_dict(weights["weights"])
    rays = patch_rays(saved["size"], np.asarray(saved["intrinsic"]))
    fold_rows = {}
    for role, snapshot, expected in (("primary", "development", DEVELOPMENT_SHA256),
                                     ("secondary", "secondary", SECONDARY_SHA256)):
        if args.fold not in (role, "both"):
            continue
        path = Path(f"datasets/camera-relative/{snapshot}.json")
        hashes[role] = check_hash(path, expected)
        if role == "primary":
            fields = frozen["development_depth_diagnostics"]
            cache, load = prior / "v1-full", read_development_depth
        else:
            cache, load = prior / "source-depth-secondary", secondary_depth
            hashes["secondary_cache"] = check_hash(cache / "receipt.json", SECONDARY_CACHE_SHA256)
            fields = json.loads((cache / "receipt.json").read_text(encoding="utf-8"))["frames"]
        metadata = {row["id"]: row for row in fields}
        fold_rows[role] = []
        for entry in cohort(path):
            rgb = args.root / "frames" / entry["id"] / "rgb.png"
            field = metadata[entry["id"]]
            with torch.inference_mode():
                _, confidence, valid, center_ray, rotation, affine, _ = get_maps(
                    rgb, load(cache, entry, rgb, field), model, reader, saved, rays, frozen["fit"])
            applied = [shifted_field(affine, valid, delta, bounds)[1] for delta in grid.values()]
            row = scores_from_fields(rays, center_ray, rotation, affine, valid, confidence, applied)
            row["selected_key"] = list(grid)[row["selected_index"]]
            for key, candidate in zip(grid, row["candidates"], strict=True):
                candidate["key"] = key
            fold_rows[role].append(dict(**entry, rgb_sha256=digest(rgb), depth_sha256=field["depth_sha256"], **row))
            print(f"{role} {entry['id']} {row['selected_key']}", flush=True)
    return dict(method="Mean two-way held-out foreground/background balanced accuracy for projected unit cube "
                       "union at native patch centers within the fixed two-patch silhouette band. Checkerboard "
                       "halves use their own strongest-confidence anchor. Ties prefer the smallest absolute offset.",
                source_only=True, optimization_updates=0, candidate_offsets=grid, boundary_radius_patches=BAND_RADIUS,
                artifacts=hashes, code_sha256=digest(Path(__file__)), folds=fold_rows,
                elapsed_seconds=perf_counter() - started)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--root", type=Path)
    parser.add_argument("--camera-run", type=Path)
    parser.add_argument("--fold", choices=("primary", "secondary", "both"), default="both")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.self_test:
        self_test()
        print("Synthetic silhouette checks passed")
        return
    if not all((args.root, args.camera_run, args.out)) or args.out.exists():
        parser.error("Supply --root, --camera-run and a fresh --out receipt path")
    result = source_receipt(args)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2, allow_nan=False)
        handle.write("\n")


if __name__ == "__main__":
    main()
