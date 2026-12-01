"""Compare material crops projected from the predicted lattice and local face support."""
import argparse
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
from PIL import Image
import torch

from material_rank import FULL, GRID, PatternAtlas
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "product-neighbor-filter"))
from neighbor_filter import (CAMERA_RUN, DATASET_ROOT, MULTIPLIER, PREVIOUS_RUN, PATCH_SIZE,
                             load_source_model, patch_candidates, replay, visible_normals)
from evaluation.training_report import trace
from training.dataset import digest, frame


WORKSPACE = Path(__file__).resolve().parents[4]
ATLAS = WORKSPACE / "workspace/artifacts/reconstruction-fixtures/floating-front-100-v1-java26.3/atlas"
EXPERIMENT = WORKSPACE / "unrenderer/runs/product-pattern-and-openings-36"
CLEANUP = WORKSPACE / "unrenderer/runs/product-neighbor-filter-36"
GRID_AXIS = (np.arange(GRID) + .5) / GRID - .5
GRID_UV = np.stack(np.meshgrid(GRID_AXIS, GRID_AXIS), -1).reshape(-1, 2)
CORNERS = np.array([[-.5, -.5], [.5, -.5], [.5, .5], [-.5, .5]])
ARMS = ("learned", "chart_only", "voxel_snap_rgb", "voxel_snap_pattern", "voxel_median_pattern")


def load(path):
    return json.loads(path.read_bytes())


def projected_crop(rgb, camera, votes, axes, signs, normal_strength, candidate,
                   midpoint, axis, sign):
    direction = np.eye(3)[axis] * sign
    center = midpoint + .5 * direction
    if direction @ center >= 0:
        return None
    tangents = np.eye(3)[[a for a in range(3) if a != axis]]
    rotation, intrinsic = camera
    points = np.r_[CORNERS, GRID_UV] @ tangents + center
    uv = (points @ rotation.T) @ intrinsic.T
    if uv[:, 2].min() <= .05:
        return None
    xy = uv[:, :2] / uv[:, 2, None]
    corners, sample = xy[:4], xy[4:]
    if np.linalg.norm(np.roll(corners, -1, axis=0) - corners, axis=1).min() < 10:
        return None
    indices = np.floor(sample).astype(int)
    in_frame = ((indices >= 0) & (indices < np.array(rgb.shape[1::-1]))).all(1)
    if in_frame.sum() < 40:
        return None
    yy, xx = (indices[in_frame] // PATCH_SIZE).T[::-1]
    supported = ((votes[yy, xx] == candidate) & (axes[yy, xx] == axis) & (signs[yy, xx] == sign)
                 & (normal_strength[yy, xx] >= .84))
    keep = np.zeros(len(FULL), dtype=bool)
    keep[in_frame] = supported
    if keep.sum() < 40 or len(set(zip(yy[supported], xx[supported], strict=True))) < 5:
        return None
    quadrant_hits = (keep.reshape(2, GRID//2, 2, GRID//2).sum(axis=(1, 3)) >= 6).sum()
    if quadrant_hits < 3:
        return None
    x, y = indices[keep].T
    samples = rgb[y, x]
    return samples, keep, corners


def readonly_rank_rows(directory, name):
    with gzip.open(directory / "source" / (name + ".json.gz"), "rt", encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


@torch.inference_mode()
def generate(args):
    torch.set_num_threads(1)
    start = perf_counter()
    panel_path = args.prior / "panel.json"
    chart_dir = args.prior / "charts"
    cache_path = chart_dir / "receipt.json"
    cache = load(cache_path)
    material_receipt_path = args.material / "source-receipt.json"
    material_receipt = load(material_receipt_path)
    if not cache["complete"] or cache["snapshot_sha256"] != digest(panel_path):
        raise ValueError("Invalid chart cache")
    if not material_receipt["complete"] or material_receipt["panel_sha256"] != digest(panel_path):
        raise ValueError("Material sources and candidate panel differ")
    if material_receipt["label_access"]:
        raise ValueError("Require source-only material chart rankings")
    by_id = {r["id"]: r for r in cache["frames"]}
    ranks_by_id = {r["id"]: r for r in material_receipt["frames"]}
    panel = load(panel_path)["frames"]
    if not (by_id.keys() == ranks_by_id.keys() == {e["id"] for e in panel}):
        raise ValueError("Incomplete source support")
    frozen = load_source_model(args.camera_run)
    intrinsic = np.asarray(frozen[2]["intrinsic"])
    atlas = PatternAtlas(args.atlas, set(frozen[2]["materials"]))
    args.out.mkdir(parents=True, exist_ok=False)
    rows = []
    for item in panel:
        name = item["id"]
        rgb_path = args.root / "frames" / name / "rgb.png"
        build, centers, confidence, valid, normals, rotation, rays, _ = replay(
            rgb_path, item["files"]["rgb.png"], by_id[name], chart_dir, frozen)
        parent_path = args.prior / "builds" / args.parent_arm / (name + ".json")
        saved_parent = load(parent_path)
        if json.loads(json.dumps(build)) != saved_parent:
            raise ValueError(f"Projected material parent differs from the saved build on {name}")
        build = saved_parent
        xyz = np.asarray([b["xyz"] for b in build["blocks"]])
        indices = {tuple(p): i for i, p in enumerate(xyz)}
        anchor = centers[valid][confidence[valid].argmax()]
        sources, _ = patch_candidates(centers, confidence, valid, xyz)
        axes, signs, strengths = visible_normals(normals, rotation, rays)
        evidence_map = defaultdict(list)
        for y, x in np.argwhere((sources >= 0) & (strengths >= .84)):
            evidence_map[sources[y, x]].append((y, x))
        path = args.fixed / (name + ".json")
        ranks_path = args.material / "source" / (name + ".json.gz")
        expected = ranks_by_id[name]
        if (digest(path), digest(ranks_path)) != (expected["adjacency_build_sha256"], expected["source_rankings_sha256"]):
            raise ValueError(f"Frozen chart material receipt mismatch for {name}")
        fixed = load(path)
        ranks = readonly_rank_rows(args.material, name)
        if len(ranks) != len(fixed["blocks"]):
            raise ValueError("Cannot match the ranked and fixed builds")
        with Image.open(rgb_path) as im:
            rgb = np.asarray(im.convert("RGB"), dtype=np.float32) / 255
        out_rows = []
        count = Counter()
        for block, ranked in zip(fixed["blocks"], ranks, strict=True):
            key = tuple(block["xyz"])
            if ranked["xyz"] != block["xyz"] or ranked["evidence_xy"] != block["evidence_xy"]:
                raise ValueError("Fixed geometry ranking order differs")
            if build["blocks"][indices[key]] != block:
                raise ValueError("Fixed placement metadata is not from the replayed parent")
            base = block["block_id"]
            chart = ranked.get("chart")
            chart_pick = chart["full"]["matches"]["closed"]["pattern_then_chroma"]["top"][0] if chart else base
            row = dict(xyz=block["xyz"], evidence_xy=block["evidence_xy"], learned=base,
                       chart_only=chart_pick, voxel_snap_rgb=chart_pick, voxel_snap_pattern=chart_pick,
                       voxel_median_pattern=chart_pick, source_chart=chart is not None)
            candidate = indices[key]
            if chart is None and len(evidence_map[candidate]) >= 5:
                py, px = np.asarray(evidence_map[candidate]).T
                signed_axes = axes[py, px] * 2 + (signs[py, px] > 0)
                mode = np.bincount(signed_axes, minlength=6).argmax()
                local = signed_axes == mode
                if local.sum() >= 5:
                    axis, sign = mode // 2, (1 if mode % 2 else -1)
                    mids = {"snap": anchor + xyz[candidate],
                            "median": np.median(centers[py[local], px[local]], axis=0)}
                    for method, midpoint in mids.items():
                        crop = projected_crop(rgb, (rotation, intrinsic), sources, axes, signs, strengths,
                                              candidate, midpoint, axis, sign)
                        if crop is None:
                            continue
                        samples, keep, corners = crop
                        matches = atlas.ranks(samples, samples, keep)["matches"]["closed"]
                        row[f"voxel_{method}_pattern"] = matches["pattern_then_chroma"]["top"][0]
                        row[f"{method}_samples"] = int(keep.sum())
                        row[f"{method}_quad"] = corners.tolist()
                        if method == "snap":
                            row["voxel_snap_rgb"] = matches["rgb_pinned"]["top"][0]
                        count[method] += 1
            out_rows.append(row)
        ranked_result = args.out / (name + ".json.gz")
        with gzip.open(ranked_result, "wt", encoding="utf-8") as stream:
            for row in out_rows:
                stream.write(json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n")
        rows.append(dict(id=name, sha256=digest(ranked_result), outputs=len(out_rows),
                         chart=int(sum(row["source_chart"] for row in out_rows)), fallback=count))
        print(f"{len(rows)}/{len(panel)} {name}: {dict(count)}", flush=True)
    result = dict(panel_sha256=digest(panel_path), cache_sha256=digest(cache_path), scorer_label_access=False,
                  material_receipt_sha256=digest(material_receipt_path), code_sha256=digest(Path(__file__)),
                  policy="Keep all chart crops. For other voxels require ≥5 same-voxel patches on one normal, "
                         "≥40 of 144 projected grid texels supported by those votes and ≥3 covered quadrants. "
                         "Compare snapped center and median unrounded center. Source crop only changes IDs.",
                  entries=rows, seconds=perf_counter()-start)
    (args.out / "source-receipt.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


def score(args):
    start = perf_counter()
    source_path = args.out / "source-receipt.json"
    source = load(source_path)
    panel_path = args.prior / "panel.json"
    if digest(panel_path) != source["panel_sha256"] or source["scorer_label_access"]:
        raise ValueError("Missing complete source-only output")
    lookup = {row["id"]: row for row in source["entries"]}
    previous = load(args.prior / "scores.json")["frames"]
    by_id = {row["id"]: row for row in previous}
    rows = []
    for entry in load(panel_path)["frames"]:
        name = entry["id"]
        old = by_id[name]
        geometry_score = old["scores"]["ordinary"][MULTIPLIER] if "scores" in old else old["multiplier"]
        shift = geometry_score["registration"]
        _, owners, visible = frame(args.root, entry, entry["split"])
        truth = {tuple(b["xyz_world"]): b["block_id"] for b in visible.values()}
        fixed = load(args.fixed / (name + ".json"))
        traced = trace(fixed, owners, visible, shift)
        path = args.out / (name + ".json.gz")
        if digest(path) != lookup[name]["sha256"]:
            raise ValueError("Source ranks changed before scoring")
        counts = Counter()
        own_by_arm, positions_by_arm = Counter(), Counter()
        picked = defaultdict(Counter)
        with gzip.open(path, "rt", encoding="utf-8") as stream:
            for line in stream:
                row = json.loads(line)
                position = tuple(a + b for a, b in zip(row["xyz"], shift, strict=True))
                if position not in truth:
                    continue
                counts["correct"] += 1
                own = traced[position][0]
                counts["own"] += own
                for arm in ARMS:
                    hit = row[arm] == truth[position]
                    positions_by_arm[arm] += hit
                    own_by_arm[arm] += hit and own
                for method in ("snap", "median"):
                    if f"{method}_samples" in row:
                        picked[method]["located"] += 1
                        picked[method]["owned"] += own
                        for arm in ARMS:
                            picked[method][arm] += own and row[arm] == truth[position]
        rows.append(dict(id=name, **counts, fit_seen=old.get("fit_family_overlap", False),
                         positioned_ids=positions_by_arm, owned_ids=own_by_arm, fallback_subset=picked))
    by_group = {}
    for key, items in (("all",rows),("fit_disjoint",[r for r in rows if not r["fit_seen"]])):
        by_group[key] = dict(frames=len(items), correct=sum(r["correct"] for r in items),
                             own=sum(r["own"] for r in items))
        for metric in ("positioned_ids", "owned_ids"):
            by_group[key][metric] = {arm: sum(row[metric][arm] for row in items) for arm in ARMS}
        by_group[key]["fallback_subset"] = {
            method: dict(sum((Counter(row["fallback_subset"][method]) for row in items), Counter()))
            for method in ("snap", "median")}
    result = dict(source_receipt_sha256=digest(source_path), evaluator_sha256=digest(Path(__file__)),
                  seconds=perf_counter()-start, groups=by_group, rows=rows)
    (args.out / "scores.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(by_group, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("generate", "score"))
    for name, default in (("root", DATASET_ROOT), ("prior", PREVIOUS_RUN), ("camera-run", CAMERA_RUN),
                          ("material", EXPERIMENT/"material"), ("fixed", CLEANUP/"adjacency"),
                          ("atlas", ATLAS), ("out", EXPERIMENT/"projected-material")):
        parser.add_argument("--" + name, default=default, type=Path)
    parser.add_argument("--parent-arm", default=MULTIPLIER)
    args = parser.parse_args()
    (generate if args.action == "generate" else score)(args)


if __name__ == "__main__":
    main()
