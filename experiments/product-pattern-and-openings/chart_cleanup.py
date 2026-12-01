"""Check whether matched material chart evidence helps remove additional extras."""
import argparse
from collections import Counter
import gzip
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from evaluation.depth_prior_pilot import fixed_score
from training.dataset import digest, frame


ARMS = ("adjacency", "chart_presence", "pattern_agreement")
LEVELS = (90, 80, 65)
METRICS = ("correct", "correct_id", "own", "own_id", "extras", "outputs")


def read(path):
    return json.loads(path.read_bytes())


def write(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def chart_evidence(record):
    chart = record.get("chart")
    if not chart:
        return False, False
    full = chart["full"]["matches"]["closed"]["pattern_then_chroma"]
    local = chart["local"]["matches"]["closed"]["pattern_then_chroma"]
    return True, (chart["full"]["luma_std"] >= .035
                  and full["sprite"][0][0] == local["sprite"][0][0])


def generate(args):
    start = perf_counter()
    panel = read(args.prior / "panel.json")
    receipt_path = args.opening / "source-receipt.json"
    material_path = args.material / "source-receipt.json"
    opening = read(receipt_path)
    material = read(material_path)
    if not opening["complete"] or not material["complete"] or material["label_access"]:
        raise ValueError("Expected complete chart and source geometry outputs")
    if material["panel_sha256"] != digest(args.prior / "panel.json"):
        raise ValueError("Chart and geometry panels differ")
    opening_by_id = {r["id"]: r for r in opening["frames"]}
    materials_by_id = {r["id"]: r for r in material["frames"]}
    args.out.mkdir(parents=True)
    rows = []
    for entry in panel["frames"]:
        name = entry["id"]
        meta = opening_by_id[name]
        parent_path = args.prior / "builds" / "wide_multiplier" / (name+".json")
        roster_path = args.opening / "adjacency" / parent_path.name
        rank_path = args.material / "source" / (name+".json.gz")
        evidence_path = args.opening / "evidence" / (name+".npz")
        if (digest(parent_path), digest(roster_path), digest(rank_path), digest(evidence_path)) != (
                meta["parent_sha256"], meta["arms"]["adjacency"]["sha256"],
                materials_by_id[name]["source_rankings_sha256"], meta["evidence_sha256"]):
            raise ValueError(f"Input hash mismatch for {name}")
        parent, roster = read(parent_path), read(roster_path)
        parent_positions = {tuple(b["xyz"]): i for i,b in enumerate(parent["blocks"])}
        with np.load(evidence_path, allow_pickle=False) as data:
            ranks = data["adjacency"][[parent_positions[tuple(b["xyz"])] for b in roster["blocks"]]]
        chart_pairs = []
        with gzip.open(rank_path, "rt", encoding="utf-8") as stream:
            for line, block in zip(stream, roster["blocks"], strict=True):
                record = json.loads(line)
                if record["xyz"] != block["xyz"] or record["evidence_xy"] != block["evidence_xy"]:
                    raise ValueError("Ranks did not use this exact block evidence")
                chart_pairs.append(chart_evidence(record))
        present, agrees = np.asarray(chart_pairs, dtype=float).T
        scores = dict(adjacency=ranks, chart_presence=ranks + .65 * present, pattern_agreement=ranks + .85 * agrees)
        xyz = np.array([b["xyz"] for b in roster["blocks"]])
        confidence = np.array([b["material_score"] for b in roster["blocks"]])
        choices = {}
        for arm, score in scores.items():
            order = np.lexsort((xyz[:,2], xyz[:,1], xyz[:,0], -confidence, -score))
            choices[arm] = {str(level): sorted(order[:(len(order) * level + 99) // 100].tolist()) for level in LEVELS}
        output = args.out / (name + ".json")
        write(output, choices)
        rows.append(dict(id=name, sha256=digest(output), roster_sha256=digest(roster_path),
                         source_chart_count=int(present.sum()), chart_agreement_count=int(agrees.sum())))
    summary = dict(panel_sha256=digest(args.prior / "panel.json"), material_receipt_sha256=digest(material_path),
                   geometry_receipt_sha256=digest(receipt_path), only_source_evidence=True,
                   source_seconds=perf_counter()-start, code_sha256=digest(Path(__file__)),
                   levels=LEVELS, policy="Thin the already adjacency-filtered build at fixed per-frame caps. "
                   "Compare archived adjacency score, +0.65 for any admitted chart, and +0.85 for textured "
                   "chart crops where full/local pattern and color select the same actual sprite.",
                   frames=rows)
    write(args.out / "source.json", summary)


def score(args):
    start = perf_counter()
    staged = read(args.out / "source.json")
    if not staged["only_source_evidence"] or staged["panel_sha256"] != digest(args.prior / "panel.json"):
        raise ValueError("Missing pinned source-only choices")
    by_id = {r["id"]: r for r in staged["frames"]}
    panel = read(args.prior / "panel.json")
    parent_scores = {r["id"]: r for r in read(args.prior / "scores.json")["frames"]}
    frames = []
    for entry in panel["frames"]:
        name = entry["id"]
        parent_row = parent_scores[name]
        old = parent_row["scores"]["ordinary"]["wide_multiplier"]
        _, owners, visible = frame(args.root, entry, entry["split"])
        truth = {tuple(b["xyz_world"]): b["block_id"] for b in visible.values()}
        path = args.opening / "adjacency" / (name + ".json")
        outputs = args.out / path.name
        if (digest(path), digest(outputs)) != (by_id[name]["roster_sha256"], by_id[name]["sha256"]):
            raise ValueError(f"Candidate readback differs for {name}")
        roster, choices = read(path), read(outputs)
        row = dict(id=name, fit_seen=parent_row["fit_family_overlap"], visible=len(truth), methods={})
        for arm, levels in choices.items():
            for level, choices_index in levels.items():
                if len(choices_index) != (len(roster["blocks"]) * int(level) + 99) // 100:
                    raise ValueError("Budget mismatch")
                subset = dict(roster, blocks=[roster["blocks"][i] for i in choices_index])
                metrics = fixed_score(entry, subset, owners, visible, truth, old["registration"])
                row["methods"][arm+"/"+level] = {key: metrics[key] for key in METRICS if key!="outputs"}
                row["methods"][arm+"/"+level]["outputs"] = len(choices_index)
        frames.append(row)
    sums = {}
    for group, rows in (("all",frames),("fit_disjoint",[r for r in frames if not r["fit_seen"]])):
        methods = {}
        for key in rows[0]["methods"]:
            methods[key] = dict(sum((Counter(r["methods"][key]) for r in rows), Counter()))
        sums[group] = dict(frames=len(rows), visible=sum(row["visible"] for row in rows), methods=methods)
    result = dict(score_seconds=perf_counter()-start, source_sha256=digest(args.out / "source.json"),
                  groups=sums, frames=frames)
    write(args.out / "scores.json", result)
    print(json.dumps(sums, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("generate","score"))
    for name in ("root","prior","opening","material","out"):
        parser.add_argument("--"+name,type=Path,required=True)
    args=parser.parse_args()
    (generate if args.action=="generate" else score)(args)


if __name__ == "__main__":
    main()
