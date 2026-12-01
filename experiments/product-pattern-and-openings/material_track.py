"""Freeze source-only material rankings on chart cells of the adjacency-cleaned builds."""

import argparse
import gzip
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
from PIL import Image, ImageDraw
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from evaluation.calibrated_depth_pilot import BASELINE_SHA256
from evaluation.camera_relative_pilot import ATLAS_RECEIPT
from evaluation.material_atlas_probe import GRID, GRID_COORDINATES, UNIT_CORNERS
from evaluation.material_atlas_swap import CROP_SIZE, NATIVE_PATCH_SIZE
from evaluation.material_shortlist import learned_values
from evaluation.texture_metric_scale import chart_convention
from training.dataset import digest
from unrenderer.native import NativeReader, native_rgb

from material_rank import FULL, LOCAL, PatternAtlas


REPO = Path("C:/code/minecraft/unrenderer")
WORKSPACE = REPO.parent
PRIOR = REPO / "runs/product-camera-texture-36"
FILTER = REPO / "runs/product-neighbor-filter-36"
OUT = REPO / "runs/product-pattern-and-openings-36/material"
DATA = Path("D:/MinecraftDatasets/visible-block-training-v1")
CHECKPOINT = WORKSPACE / "unrenderer-worktrees/camera-relative/runs/camera-pilot/baseline.pt"
ATLAS = WORKSPACE / "workspace/artifacts/reconstruction-fixtures/floating-front-100-v1-java26.3/atlas"
SOURCE_RECEIPT_SHA = "6e974f62066bfae18feb1580471cb9f24e32325442e4c4a0ba77080d3e3ae432"
PRODUCT_PANEL_SHA = "b4215818351ba4409f8f440ef33215f5a040a6156d3f43a022108f125a45f82e"
PRODUCT_COHORT_SHA = "3876be2ee915c9eb4f6a4cab25261be0d8b8aaa80d6b6f2582ed2940ad3b80f5"
MIN_GRID_COVERAGE = .75
MIN_NORMAL_AGREEMENT = .65
MIN_PROJECTED_SIDE = 12.0
CENTERS = GRID_COORDINATES.T.copy()
CENTERS[:, 1] = 1 - CENTERS[:, 1]


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, content):
    path.write_text(json.dumps(content, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n")


def check(path, wanted):
    value = digest(path)
    if value != wanted:
        raise ValueError(f"Frozen input differs at {path}: {value} != {wanted}")
    return value


def project(matrix, points):
    xyw = points @ matrix.T
    with np.errstate(divide="ignore", invalid="ignore"):
        return xyw[..., :2] / xyw[..., 2:]


def chart_mask(contours, rgb_shape):
    """Rasterize source-derived contours with even-odd support, at native pixel centers."""
    height, width = rgb_shape[:2]
    points = np.concatenate(contours)
    xy0 = np.maximum(np.floor(points.min(0)).astype(int), 0)
    xy1 = np.minimum(np.ceil(points.max(0)).astype(int) + 1, [width, height])
    shape = xy1 - xy0
    if (shape <= 0).any():
        return None
    mask = np.zeros(shape[::-1], dtype=bool)
    for polygon in contours:
        image = Image.new("1", tuple(shape))
        ImageDraw.Draw(image).polygon([tuple(p) for p in polygon - xy0 - .5], fill=1)
        mask ^= np.asarray(image)
    return xy0, mask


def inside(xy, xy0, mask):
    relative = np.zeros(xy.shape, dtype=np.int32)
    valid = np.isfinite(xy).all(-1)
    relative[valid] = np.floor(xy[valid]).astype(np.int32) - xy0
    valid &= ((relative >= 0) & (relative < mask.shape[::-1])).all(-1)
    x, y = relative[valid].T
    valid[valid] = mask[y, x]
    return valid


def quad_for_cell(matrix, uv):
    return project(matrix, np.c_[UNIT_CORNERS + uv, np.ones(4)])


def chart_support(chart, surfaces, rgb_shape):
    source = surfaces.get(chart["id"])
    if source is not None:
        width, height = source["size"]
        mask = np.zeros((height, width), dtype=bool)
        for y, left, right in source["runs"]:
            mask[y, left:right] = True
        return np.zeros(2, dtype=int), mask, np.array([width, height]) / rgb_shape[1::-1]
    contours = [np.asarray(poly, dtype=np.float64) for poly in chart.get("support_contours", []) if len(poly) >= 3]
    if contours and (support := chart_mask(contours, rgb_shape)) is not None:
        return *support, 1
    return None


def sample_chart_cells(packet, surfaces, rgb, blocks, normals):
    patch_xy = np.array([block["evidence_xy"] for block in blocks])
    x, y = patch_xy.T
    image_xy = patch_xy * NATIVE_PATCH_SIZE + NATIVE_PATCH_SIZE // 2 + .5
    patch_normals = normals[y, x]
    selected = [None for _ in blocks]
    candidates = {}
    for chart in packet["charts"]:
        matrix = np.asarray(chart["H"], dtype=np.float64)
        if matrix.shape != (3, 3) or not np.isfinite(matrix).all():
            continue
        try:
            inverse = np.linalg.inv(matrix)
        except np.linalg.LinAlgError:
            continue
        support = chart_support(chart, surfaces, rgb.shape)
        if support is None:
            continue
        xy0, mask, scale = support
        normal = np.asarray(chart["normal_camera"], dtype=np.float32)
        denominator = np.linalg.norm(patch_normals, axis=1) * max(float(np.linalg.norm(normal)), 1e-8)
        agreement = (patch_normals @ normal) / np.maximum(denominator, 1e-8)
        eligible = np.flatnonzero(inside(image_xy * scale, xy0, mask) & (agreement >= MIN_NORMAL_AGREEMENT))
        uv = project(inverse, np.c_[image_xy[eligible], np.ones(len(eligible))])
        cells = {(cell["u"], cell["v"]) for cell in chart["cells"]}
        for index, position in zip(eligible, uv, strict=True):
            if not np.isfinite(position).all():
                continue
            cell = tuple(np.floor(position).astype(int).tolist())
            if cell not in cells:
                continue
            key = (chart["id"], *cell)
            if key not in candidates:
                quad = quad_for_cell(matrix, cell)
                minimum_side = np.linalg.norm(np.roll(quad, -1, axis=0) - quad, axis=1).min()
                uv1 = CENTERS.copy()
                uv1[:, :2] += cell
                sample_points = project(matrix, uv1)
                kept = inside(sample_points * scale, xy0, mask)
                if (not np.isfinite(quad).all() or minimum_side < MIN_PROJECTED_SIDE
                        or kept.mean() < MIN_GRID_COVERAGE or kept[LOCAL].mean() < MIN_GRID_COVERAGE):
                    candidates[key] = None
                else:
                    samples_xy = np.full((GRID**2, 2), -1, dtype=np.int16)
                    samples_xy[kept] = np.floor(sample_points[kept]).astype(np.int16)
                    candidates[key] = (samples_xy, kept, quad, float(minimum_side))
            candidate = candidates[key]
            if candidate is None:
                continue
            _, kept, _, minimum_side = candidate
            quality = (-round(float(agreement[index]), 5), -int(kept.sum()), -minimum_side, key)
            if selected[index] is None or quality < selected[index][0]:
                selected[index] = (quality, key)
    return [item[1] if item is not None else None for item in selected], candidates


def model_ranking(probabilities, vocabulary, xy):
    x, y = xy.T
    scores = learned_values(probabilities, y, x)
    ordered = np.argsort(-scores, kind="stable")[:5]
    return [vocabulary[i] for i in ordered]


def legacy_crop(image, native, atlas, probabilities, vocabulary, evidence):
    cx, cy = (NATIVE_PATCH_SIZE * a + NATIVE_PATCH_SIZE // 2 for a in evidence)
    radius = CROP_SIZE // 2
    x0, y0 = max(0, cx - radius), max(0, cy - radius)
    x1, y1 = min(image.width, cx + radius), min(image.height, cy + radius)
    pixels = native[y0:y1, x0:x1].reshape(-1, 3)
    grid = image.crop((x0, y0, x1, y1)).resize((GRID, GRID), Image.Resampling.BOX)
    samples = np.asarray(grid, dtype=np.float32).reshape(-1, 3) / 255
    ranks, _ = atlas.base.rank_with_scores(pixels, samples, FULL)
    yy, xx = np.mgrid[y0:y1, x0:x1]
    learned = model_ranking(probabilities, vocabulary, np.stack((xx.ravel(), yy.ravel()), axis=-1))
    return dict(learned=learned, rgb_closed=ranks["atlas_closed"], rgb_open=ranks["atlas_open"],
                bounds=[x0, y0, x1, y1])


def crop_contexts(candidate, rgb, atlas, probabilities, vocabulary, *, verify):
    samples_xy, kept, _, _ = candidate
    contexts = {}
    for name, mask in (("full", kept), ("local", kept & LOCAL)):
        xy = samples_xy[mask]
        x, y = xy.T
        samples = rgb[y, x]
        context = atlas.ranks(samples, samples, mask, verify=verify)
        context["learned"] = model_ranking(probabilities, vocabulary, xy)
        contexts[name] = context
    return contexts


def rank_frame(image, blocks, normals, packet, surfaces, atlas, probabilities, vocabulary):
    rgb = np.asarray(image, dtype=np.float32) / 255
    keys, chart_candidates = sample_chart_cells(packet, surfaces, rgb, blocks, normals)
    chart_xy = np.full((len(blocks), GRID**2, 2), -1, dtype=np.int16)
    chart_quad = np.full((len(blocks), 4, 2), np.nan, dtype=np.float32)
    memo = {}
    records = []
    for index, (block, key) in enumerate(zip(blocks, keys, strict=True)):
        evidence = block["evidence_xy"]
        px, py = evidence
        winner_values = probabilities[py, px]
        winner = np.argsort(-winner_values, kind="stable")[:5]
        learned = [vocabulary[i] for i in winner]
        if learned[0] != block["block_id"] or abs(float(winner_values[winner[0]]) - block["material_score"]) > 1e-5:
            raise ValueError(f"Saved material winner did not replay at {evidence}")
        record = dict(xyz=block["xyz"], evidence_xy=evidence, learned=learned,
                      material_score=block["material_score"],
                      legacy=legacy_crop(image, rgb, atlas, probabilities, vocabulary, evidence))
        if key is not None:
            candidate = chart_candidates[key]
            if key not in memo:
                memo[key] = crop_contexts(candidate, rgb, atlas, probabilities, vocabulary, verify=not memo)
            record["chart"] = dict(id=key[0], uv=key[1:], min_side=candidate[3], **memo[key])
            chart_xy[index] = candidate[0]
            chart_quad[index] = candidate[2]
        records.append(record)
    return records, chart_xy, chart_quad, len(memo)


@torch.inference_mode()
def source(args):
    started = perf_counter()
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    check(args.checkpoint, BASELINE_SHA256)
    if args.panel == PRIOR / "panel.json":
        check(args.panel, PRODUCT_PANEL_SHA)
        check(args.selector, SOURCE_RECEIPT_SHA)
    manifest = read(args.panel)
    entries = manifest["frames"]
    if args.panel == PRIOR / "panel.json" and (manifest["cohort_sha256"], len(entries)) != (PRODUCT_COHORT_SHA, 36):
        raise ValueError("Expected the exact fixed 36-frame product panel")
    selector = read(args.selector)
    frozen = {row["id"]: row for row in selector["frames"]}
    if not selector["complete"] or set(frozen) != {row["id"] for row in entries}:
        raise ValueError("Expected one complete source build and chart receipt per frame")
    if args.prefix:
        entries = entries[:args.prefix]
    for row in entries:
        if row["split"] not in ("train", "validation") or Path(row["id"]).name != row["id"]:
            raise ValueError("Only frozen nonsealed RGBs are permitted")
    saved = torch.load(args.checkpoint, weights_only=True, map_location="cpu")
    vocabulary = saved["materials"]
    model = NativeReader(len(vocabulary), saved.get("coordinate_sizes")).eval()
    model.load_state_dict(saved["weights"])
    atlas = PatternAtlas(args.atlas, vocabulary)
    if atlas.base.receipt != ATLAS_RECEIPT:
        raise ValueError("Expected the pinned Java 26.3 atlas")
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    (out / "source").mkdir()
    code = {filename: digest(Path(__file__).with_name(filename)) for filename in ("material_rank.py", "material_track.py")}
    rows = []
    for entry in entries:
        start = perf_counter()
        name = entry["id"]
        basis = frozen[name]
        rgb_path = args.root / "frames" / name / "rgb.png"
        rgb_hash = check(rgb_path, entry["files"]["rgb.png"])
        if rgb_hash != basis["rgb_sha256"]:
            raise ValueError(f"RGB did not match source selector: {name}")
        chart = args.charts / name / "charts.json"
        chart_sha = check(chart, basis["charts_sha256"])
        packet = read(chart)
        chart_convention(packet, rgb_hash)
        surface_path = chart.parent / "source-handoff" / "surfaces.json"
        surface_sha = check(surface_path, packet["surfaces_sha256"])
        surfaces = {plane["id"]: plane["support"] for plane in read(surface_path)["planes"]}
        field = args.charts / f"{name}.npz"
        field_sha = check(field, basis["field_sha256"])
        with np.load(field, allow_pickle=False) as maps:
            normals = maps["normal"]
        build_path = args.builds / f"{name}.json"
        build_sha = check(build_path, basis["arms"][args.selector_arm]["sha256"])
        build = read(build_path)
        blocks = build["blocks"]
        if len({tuple(block["xyz"]) for block in blocks}) != len(blocks):
            raise ValueError(f"Duplicate fixed coordinates: {name}")
        with Image.open(rgb_path) as opened:
            image = opened.convert("RGB")
        probabilities = model(native_rgb(rgb_path)[None])[0][0].softmax(0)[1:].permute(1, 2, 0).contiguous().numpy()
        if tuple(probabilities.shape[:2][::-1]) != tuple(build["evidence_size"]):
            raise ValueError(f"Learned head and fixed geometry scales differ: {name}")
        records, sample_xy, quads, unique_cells = rank_frame(image, blocks, normals, packet, surfaces, atlas,
                                                             probabilities, vocabulary)
        ranked_path = out / "source" / f"{name}.json.gz"
        with gzip.open(ranked_path, "wt", encoding="utf-8", newline="\n", compresslevel=3) as stream:
            for record in records:
                stream.write(json.dumps(record, separators=(",", ":"), allow_nan=False) + "\n")
        samples_path = out / "source" / f"{name}.npz"
        np.savez_compressed(samples_path, xy=sample_xy, quad=quads)
        covered = sum("chart" in record for record in records)
        row = dict(id=name, outputs=len(records), chart_covered=covered, unique_chart_cells=unique_cells,
                   source_rankings_sha256=digest(ranked_path), sample_coordinates_sha256=digest(samples_path),
                   adjacency_build_sha256=build_sha, rgb_sha256=rgb_hash, chart_sha256=chart_sha,
                   surface_sha256=surface_sha,
                   fields_sha256=field_sha, seconds=perf_counter() - start)
        rows.append(row)
        print(f"{len(rows)}/{len(entries)} {name}: {covered}/{len(records)} chart-supported, {unique_cells} distinct, {row['seconds']:.2f}s", flush=True)
    write(out / "source-receipt.json", dict(
        complete=True, smoke_prefix=args.prefix, label_access=False, frame_count=len(rows),
        code_sha256=code, checkpoint_sha256=BASELINE_SHA256, panel_sha256=digest(args.panel),
        selector_sha256=digest(args.selector), selector_arm=args.selector_arm,
        catalog_counts={name: len(values) for name, values in atlas.base.support.items()},
        atlas=atlas.base.receipt, atlas_assets=atlas.assets, learned_vocabulary=vocabulary,
        paths={key: str(getattr(args, key)) for key in ("root", "panel", "selector", "charts", "builds", "checkpoint", "atlas")},
        runtime=dict(python=sys.version, torch=str(torch.__version__), numpy=np.__version__, device="cpu", threads=args.threads),
        settings=dict(grid=GRID, local="central 6x6 of matched 12x12 texel grid", legacy_crop_native=CROP_SIZE,
                      min_chart_sample_coverage=MIN_GRID_COVERAGE, minimum_projected_side=MIN_PROJECTED_SIDE,
                      minimum_normal_agreement=MIN_NORMAL_AGREEMENT,
                      source_selection="Sampled winning patch point, stored chart cell, source contour, predicted normal. Tie by better normal agreement, contour coverage, then minimum projected side.",
                      search_policy="All closed sprites. Open shared beam is closed sprites plus 64 each by pinned RGB rough, grayscale contrast/edge rough, and flat chroma rough. Pinned RGB original shortlist is unchanged."),
        elapsed_seconds=perf_counter() - started,
        outputs=sum(row["outputs"] for row in rows), chart_covered=sum(row["chart_covered"] for row in rows),
        frames=rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name, default in (("out", OUT), ("root", DATA), ("panel", PRIOR / "panel.json"),
                          ("selector", FILTER / "source-receipt.json"), ("charts", PRIOR / "charts"),
                          ("builds", FILTER / "adjacency"), ("checkpoint", CHECKPOINT), ("atlas", ATLAS)):
        parser.add_argument("--" + name, type=Path, default=default)
    parser.add_argument("--selector-arm", default="adjacency")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--prefix", type=int)
    source(parser.parse_args())


if __name__ == "__main__":
    main()
