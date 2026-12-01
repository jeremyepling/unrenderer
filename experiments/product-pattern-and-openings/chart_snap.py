"""Test whether a repeated texture chart can move block proposals onto a coherent lattice."""
import argparse
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "product-neighbor-filter"))
from neighbor_filter import (CAMERA_RUN, DATASET_ROOT, PREVIOUS_RUN, load_source_model, replay, serialize)
from evaluation.depth_prior_pilot import fixed_score
from evaluation.native_scale_score import ARMS as SCALE_ARMS
from evaluation.texture_metric_scale import chart_intercept
from training.dataset import digest, frame


WORKSPACE = Path(__file__).resolve().parents[4]
EXPERIMENT = WORKSPACE / "unrenderer/runs/product-pattern-and-openings-36"
FIXED = WORKSPACE / "unrenderer/runs/product-neighbor-filter-36/adjacency"
METHODS = ("parent", "absolute_chart", "anchored_chart", "normal_only")
MIN_CELLS = 8
MAX_STEP = 2
MIN_NORMAL = .90


def read(path):
    return json.loads(path.read_bytes())


def chart_center(chart, cells, intrinsic, rotation, anchor):
    h = np.linalg.solve(intrinsic, np.asarray(chart["H"], dtype=float))
    lengths = np.linalg.norm(h[:, :2], axis=0)
    planes = np.c_[np.asarray(cells)+.5, np.ones(len(cells))] @ h.T
    planes = planes * (np.sign(np.median(planes[:, 2])) / lengths.mean())
    normal = np.asarray(chart["normal_camera"], dtype=float)
    normal /= np.linalg.norm(normal)
    if normal @ np.median(planes, axis=0) > 0:
        normal = -normal
    cube = (planes - .5 * normal) @ rotation - anchor
    world_normal = normal @ rotation
    axis = int(np.argmax(abs(world_normal)))
    if abs(world_normal[axis]) < MIN_NORMAL:
        return None
    return np.rint(cube).astype(int), axis


def proposals(chart, rows, intrinsic, rotation, anchor):
    cells = sorted(rows)
    if len(cells) < MIN_CELLS:
        return {}, {}
    decoded = chart_center(chart, cells, intrinsic, rotation, anchor)
    if decoded is None:
        return {}, {}
    targets, axis = decoded
    evidence = [rows[key] for key in cells]
    parent = np.asarray([row[1]["xyz"] for row in evidence])
    delta = parent - targets
    offset = np.rint(np.median(delta, axis=0)).astype(int)
    consensus = (np.max(abs(delta-offset), axis=1) <= 1).mean()
    if consensus < .60:
        return {}, {}
    shifted = targets + offset
    normal = parent.copy()
    normal[:, axis] = shifted[:, axis]
    variants = {}
    for arm, replacements in (("absolute_chart", targets), ("anchored_chart", shifted), ("normal_only", normal)):
        variants[arm] = [(index, tuple(new.tolist()), block["material_score"])
                         for (index, block), old, new in zip(evidence, parent, replacements, strict=True)
                         if 0 < abs(old-new).sum() <= MAX_STEP]
    return variants, dict(cells=len(cells), normal_axis=axis, consensus=float(consensus), offset=offset.tolist())


def moved(build, requests):
    original = build["blocks"]
    chosen = dict()
    occupied = {tuple(row["xyz"]) for row in original}
    # An existing voxel is kept when a candidate wants its coordinate.
    for index, target, rank in sorted(requests,key=lambda row:(-row[2], row[0], row[1])):
        if index not in chosen and target not in occupied:
            chosen[index] = target
            occupied.add(target)
    result = [dict(row, xyz=list(chosen[i])) if i in chosen else row for i, row in enumerate(original)]
    return dict(build, blocks=result), len(chosen)


@torch.inference_mode()
def stage(args):
    start = perf_counter()
    torch.set_num_threads(1)
    frozen = load_source_model(args.camera_run)
    intrinsic = np.asarray(frozen[2]["intrinsic"])
    slope = frozen[4]["global_affine"][0]
    cache = args.prior / "charts"
    panel_file = args.prior / "panel.json"
    cache_file = cache / "receipt.json"
    ruler_file = args.ruler / "source.json"
    mat_file = args.material / "source-receipt.json"
    cached = {r["id"]:r for r in read(cache_file)["frames"]}
    entries = read(panel_file)["frames"]
    ruler = {r["id"]:r for r in read(ruler_file)["frames"]}
    mat = read(mat_file)
    if mat["label_access"] or mat["panel_sha256"] != digest(panel_file):
        raise ValueError("Expected matching source chart selections")
    materials = {r["id"]:r for r in mat["frames"]}
    for arm in METHODS:
        (args.out / arm).mkdir(parents=True, exist_ok=False)
    rows = []
    for entry in entries:
        name = entry["id"]
        rgb = args.root / "frames"/name/"rgb.png"
        _, centers, confidence, valid, _, rotation, _, _ = replay(rgb, entry["files"]["rgb.png"],
                                                                 cached[name], cache, frozen)
        anchor = centers[valid][confidence[valid].argmax()]
        chart_path = cache / name / "charts.json"
        fields = cache / (name + ".npz")
        rank_path = args.material / "source" / (name + ".json.gz")
        fixed_path = args.fixed / (name + ".json")
        if (digest(rank_path), digest(fixed_path), digest(chart_path)) != (
                materials[name]["source_rankings_sha256"], materials[name]["adjacency_build_sha256"],
                ruler[name]["chart_sha256"]):
            raise ValueError(f"Source artifacts do not agree on {name}")
        packet = read(chart_path)
        build = read(fixed_path)
        by_chart = defaultdict(dict)
        with gzip.open(rank_path, "rt", encoding="utf-8") as stream:
            for i, (line, block) in enumerate(zip(stream, build["blocks"], strict=True)):
                rec = json.loads(line)
                if rec["xyz"] != block["xyz"] or rec["evidence_xy"] != block["evidence_xy"]:
                    raise ValueError("Fixed evidence does not match saved chart crops")
                if "chart" not in rec:
                    continue
                c = rec["chart"]
                cell = tuple(c["uv"])
                old = by_chart[c["id"]].get(cell)
                if old is None or old[1]["material_score"] < block["material_score"]:
                    by_chart[c["id"]][cell] = (i, block)
        verified = {row["id"] for row in ruler[name]["charts"]
                    if row["reason"] == "verified" and .95 <= row["best"]["pitch"] <= 1.05}
        moves, audit = defaultdict(list), {}
        with np.load(fields, allow_pickle=False) as arrays:
            raw = arrays["depth"]
        for chart in packet["charts"]:
            chart_id = chart["id"]
            if chart_id not in verified or chart_id not in by_chart:
                continue
            _, witnesses = chart_intercept(chart, raw, intrinsic, slope)
            if len(witnesses) < MIN_CELLS:
                continue
            requested, summary = proposals(chart, by_chart[chart_id], intrinsic, rotation, anchor)
            if summary:
                audit[chart_id] = summary
                for arm, delta in requested.items():
                    moves[arm].extend(delta)
        outputs = {}
        for arm in METHODS:
            change, count = moved(build, moves[arm])
            out_path = args.out / arm / (name + ".json")
            out_path.write_bytes(serialize(change))
            outputs[arm] = dict(sha256=digest(out_path), moves=count)
        rows.append(dict(id=name, frame_sha256=entry["frame_sha256"], outputs=outputs, charts=audit))
        print(f"{len(rows)}/{len(entries)} {name} {', '.join(str(outputs[m]['moves']) for m in METHODS)}", flush=True)
    result = dict(panel_sha256=digest(panel_file), source_label_access=False, selector_sha256=digest(Path(__file__)),
                  material_source_sha256=digest(mat_file), ruler_source_sha256=digest(ruler_file), frames=rows,
                  settings=dict(minimum_cells=MIN_CELLS, maximum_move=MAX_STEP, min_normal=MIN_NORMAL,
                                minimum_consensus=.60, position_budget="unchanged", texture_pitch_check="verified 0.95–1.05"),
                  seconds=perf_counter()-start)
    (args.out/"source.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")


def score(args):
    start = perf_counter()
    source = read(args.out/"source.json")
    panel = args.prior/"panel.json"
    if source["source_label_access"] or source["panel_sha256"] != digest(panel):
        raise ValueError("Expected exact source run")
    scores = {r["id"]:r for r in read(args.prior/"scores.json")["frames"]}
    staged = {r["id"]:r for r in source["frames"]}
    rows=[]
    for entry in read(panel)["frames"]:
        name = entry["id"]
        receipt = staged[name]
        row = scores[name]
        original = row["scores"]["ordinary"]["wide_multiplier"] if "scores" in row else row["multiplier"]
        _, owners, visible = frame(args.root, entry, entry["split"])
        truth = {tuple(b["xyz_world"]):b["block_id"] for b in visible.values()}
        metrics = {}
        for arm in METHODS:
            path = args.out/arm/(name+".json")
            if digest(path) != receipt["outputs"][arm]["sha256"]:
                raise ValueError(f"Staged source build changed: {name}")
            build = read(path)
            values = fixed_score(entry, build, owners, visible, truth, original["registration"])
            metrics[arm] = {key:values[key] for key in ("correct","correct_id","own","own_id","extras")}
            metrics[arm]["moved"] = receipt["outputs"][arm]["moves"]
        rows.append(dict(id=name,fit_seen=row.get("fit_family_overlap",False),visible=len(truth),scores=metrics))
    totals = {}
    for group, examples in (("all",rows),("fit_disjoint",[r for r in rows if not r["fit_seen"]])):
        totals[group] = {arm:dict(sum((Counter(r["scores"][arm]) for r in examples),Counter())) for arm in METHODS}
    result=dict(seconds=perf_counter()-start, source_sha256=digest(args.out/"source.json"), groups=totals,frames=rows)
    (args.out/"scores.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(totals,indent=2),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("stage","score"))
    for name, default in (("root", DATASET_ROOT), ("prior", PREVIOUS_RUN), ("camera-run", CAMERA_RUN),
                          ("fixed", FIXED), ("material", EXPERIMENT/"material"), ("ruler", EXPERIMENT/"ruler"),
                          ("out", EXPERIMENT/"chart-snap")):
        parser.add_argument("--"+name,default=default,type=Path)
    args=parser.parse_args()
    (stage if args.action=="stage" else score)(args)


if __name__=="__main__":
    main()
