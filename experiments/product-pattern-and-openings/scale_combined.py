"""Compare bounded ruler fallback with identical cleanup and material policies."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
from PIL import Image
import torch

from material_rank import PatternAtlas
from material_track import rank_frame
from opening_filter import candidate_ranks, output_order, subset
from ruler_local import GLOBAL
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"product-neighbor-filter"))
from neighbor_filter import (CAMERA_RUN, DATASET_ROOT, MULTIPLIER, load_source_model, replay, serialize)
from evaluation.calibrated_depth_pilot import predicted_fields
from evaluation.depth_prior_pilot import fixed_score
from evaluation.front100_ruler_multiplier import RULER_CLIP_BLOCKS
from evaluation.material_swap import fingerprint
from training.dataset import digest, frame
from unrenderer.camera_relative import build_from_centers
from unrenderer.native import native_rgb


WORKSPACE = Path(__file__).resolve().parents[4]
ATLAS = WORKSPACE / "workspace/artifacts/reconstruction-fixtures/floating-front-100-v1-java26.3/atlas"
METHODS = ("incumbent", "global_fallback")
POLICIES = ("learned", "chart_pattern_legacy", "chart_pattern_learned")


def read(path):
    return json.loads(path.read_bytes())


def typed_builds(build, rgb, packet, surface_path, normals, model, vocabulary, atlas):
    surfaces = {plane["id"]: plane["support"] for plane in read(surface_path)["planes"]}
    with Image.open(rgb) as opened:
        image = opened.convert("RGB")
    probabilities = model(native_rgb(rgb)[None])[0][0].softmax(0)[1:].permute(1,2,0).contiguous().numpy()
    rows, *_ = rank_frame(image, build["blocks"], normals, packet, surfaces, atlas, probabilities, vocabulary)
    results = {"learned": build}
    fallback = {"chart_pattern_legacy": "rgb_closed", "chart_pattern_learned": None}
    for name, outside in fallback.items():
        blocks = []
        for old, row in zip(build["blocks"], rows, strict=True):
            if tuple(old["xyz"]) != tuple(row["xyz"]):
                raise ValueError("Source crop rows disagree with the fixed build")
            chart = row.get("chart")
            if chart:
                selected = chart["full"]["matches"]["closed"]["pattern_then_chroma"]["top"][0]
            elif outside:
                selected = row["legacy"][outside][0]
            else:
                selected = old["block_id"]
            blocks.append(dict(old, block_id=selected))
        results[name] = dict(build, blocks=blocks)
    return results


@torch.inference_mode()
def generate(args):
    start = perf_counter()
    torch.set_num_threads(1)
    panel_path = args.prior / "panel.json"
    source_path = args.ruler / "source.json"
    panel = read(panel_path)
    source = read(source_path)
    source_by_id = {row["id"]: row for row in source["frames"]}
    cache = args.prior / "charts"
    fields = {row["id"]: row for row in read(cache/"receipt.json")["frames"]}
    frozen = load_source_model(args.camera_run)
    model, reader, saved, rays, _ = frozen
    vocabulary = saved["materials"]
    atlas = PatternAtlas(args.atlas, vocabulary)
    args.out.mkdir(parents=True,exist_ok=False)
    rows = []
    for entry in panel["frames"]:
        name = entry["id"]
        source_row = source_by_id[name]
        if not source_row["local"]["applied"]:
            continue
        rgb = args.root/"frames"/name/"rgb.png"
        old, centers, confidence, valid, normals, rotation, _, _ = replay(
            rgb, entry["files"]["rgb.png"], fields[name], cache, frozen)
        scale = source_row["local"]["multiplier"]
        ids, second_confidence, _, _, second_valid, _, _ = predicted_fields(rgb, model, reader, saved, rays)
        if not np.array_equal(valid, second_valid) or not np.array_equal(confidence, second_confidence):
            raise ValueError(f"Foreground did not reproduce for {name}")
        depth = centers @ rotation[2]
        alternate_centers = centers.copy()
        alternate_centers[valid] *= (np.clip(depth[valid] * scale,*RULER_CLIP_BLOCKS) / depth[valid])[:,None]
        alternate = build_from_centers(alternate_centers, ids, confidence, vocabulary)
        if (fingerprint(old), fingerprint(alternate)) != (source_row["builds"][MULTIPLIER], source_row["builds"][GLOBAL]):
            raise ValueError(f"Frozen ruler build did not reproduce for {name}")
        candidates = [candidate_ranks(b,c,confidence,valid) for b,c in ((old,centers),(alternate,alternate_centers))]
        budget = min(group.budget for group in candidates)
        chart = cache/name/"charts.json"
        packet = read(chart)
        surfaces = chart.parent/"source-handoff"/"surfaces.json"
        if digest(surfaces) != packet["surfaces_sha256"]:
            raise ValueError(f"Source chart contour packet changed for {name}")
        hashes = {}
        for arm, build, candidate in zip(METHODS,(old,alternate),candidates,strict=True):
            index = output_order(candidate.xyz,candidate.material_score,candidate.adjacency)
            fixed = subset(build,index,budget)
            named = typed_builds(fixed,rgb,packet,surfaces,normals,model,vocabulary,atlas)
            for policy, value in named.items():
                key = arm+"/"+policy
                path = args.out/key/(name+".json")
                path.parent.mkdir(parents=True,exist_ok=True)
                path.write_bytes(serialize(value))
                hashes[key] = digest(path)
        rows.append(dict(id=name, scale=scale, budget=budget, builds=hashes))
        print(name,budget,flush=True)
    result = dict(frames=rows, panel_sha256=digest(panel_path), ruler_source_sha256=digest(source_path),
                  code_sha256=digest(Path(__file__)), elapsed_seconds=perf_counter()-start,
                  scope="Condition on cases selected by the frozen source-only fallback. "
                        "Choose the smaller of the two adjacency budgets per frame; compute all materials from RGB.")
    (args.out/"source.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")


def score(args):
    metrics=("correct","correct_id","own","own_id","extras")
    source_path = args.out/"source.json"
    source = read(source_path)
    snapshot = args.prior/"panel.json"
    if source["panel_sha256"] != digest(snapshot):
        raise ValueError("Incorrect stage manifest")
    panel = {row["id"]:row for row in read(snapshot)["frames"]}
    roster = {row["id"]:row for row in read(args.ruler/"scores.json")["frames"]}
    frames = []
    for entry in source["frames"]:
        name = entry["id"]
        capture = panel[name]
        scores = roster[name]["placement"]["ordinary"]
        old_shift = scores[MULTIPLIER]["registration"]
        _, owners, visible = frame(args.root,capture,capture["split"])
        truth = {tuple(b["xyz_world"]):b["block_id"] for b in visible.values()}
        row = dict(id=name, visible=len(truth), budget=entry["budget"], results={})
        for key, sha in entry["builds"].items():
            path = args.out/key/(name+".json")
            if digest(path) != sha:
                raise ValueError(f"Frozen typed output changed for {name}")
            build = read(path)
            shift = scores[GLOBAL]["registration"] if key.startswith("global_fallback") else old_shift
            for rule, translation in (("standalone",shift),("old_shift",old_shift)):
                result = fixed_score(capture,build,owners,visible,truth,translation)
                row["results"][rule+"/"+key] = {k:result[k] for k in metrics}
        frames.append(row)
    sums = {name:dict(sum((Counter(row["results"][name]) for row in frames),Counter()))
            for name in frames[0]["results"]} if frames else {}
    result = dict(source_sha256=digest(source_path), frames=frames, totals=sums,
                  visible=sum(row["visible"] for row in frames), budget=sum(row["budget"] for row in frames))
    (args.out/"scores.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(sums,indent=2),flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("generate","score"))
    parser.add_argument("--root",type=Path,default=DATASET_ROOT)
    parser.add_argument("--atlas",type=Path,default=ATLAS)
    parser.add_argument("--camera-run",type=Path,default=CAMERA_RUN)
    for key in ("prior","ruler","out"):
        parser.add_argument("--"+key,type=Path,required=True)
    args = parser.parse_args()
    (generate if args.action=="generate" else score)(args)


if __name__=="__main__":
    main()
