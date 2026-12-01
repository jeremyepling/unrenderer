"""Apply frozen block-ID decisions to the same evidence patches after lattice relocation."""
import argparse
from collections import Counter
import gzip
import json
from pathlib import Path
from time import perf_counter

from evaluation.depth_prior_pilot import fixed_score
from training.dataset import digest, frame


ARMS = ("parent", "absolute_chart", "anchored_chart", "normal_only")
POLICIES = ("learned", "pattern_legacy", "pattern_learned")


def read(path):
    return json.loads(path.read_bytes())


def generate(args):
    panel = read(args.prior / "panel.json")
    source_path = args.snap / "source.json"
    source = read(source_path)
    material_path = args.material / "source-receipt.json"
    material = read(material_path)
    if source["source_label_access"] or material["label_access"]:
        raise ValueError("Expected frozen screenshot-only inputs")
    if source["panel_sha256"] != material["panel_sha256"] or source["material_source_sha256"] != digest(material_path):
        raise ValueError("The two source decisions refer to different evidence")
    geometry = {r["id"]: r for r in source["frames"]}
    recognition = {r["id"]: r for r in material["frames"]}
    counters = []
    for entry in panel["frames"]:
        name = entry["id"]
        ranks_path = args.material / "source" / (name + ".json.gz")
        if digest(ranks_path) != recognition[name]["source_rankings_sha256"]:
            raise ValueError("Material source changed")
        with gzip.open(ranks_path, "rt", encoding="utf-8") as stream:
            ranks = {tuple(row["evidence_xy"]): row for row in map(json.loads, stream)}
        paths = {}
        for arm in ARMS:
            old_path = args.snap / arm / (name + ".json")
            if digest(old_path) != geometry[name]["outputs"][arm]["sha256"]:
                raise ValueError("Lattice snap stage changed")
            build = read(old_path)
            for policy in POLICIES:
                output = []
                for block in build["blocks"]:
                    ranked = ranks[tuple(block["evidence_xy"])]
                    if ranked["learned"][0] != block["block_id"]:
                        raise ValueError("Material source and saved learned IDs differ")
                    if policy != "learned" and "chart" in ranked:
                        material_id = ranked["chart"]["full"]["matches"]["closed"]["pattern_then_chroma"]["top"][0]
                    elif policy == "pattern_legacy":
                        material_id = ranked["legacy"]["rgb_closed"][0]
                    else:
                        material_id = block["block_id"]
                    output.append(dict(block, block_id=material_id))
                setting = arm + "/" + policy
                path = args.out / setting / (name + ".json")
                path.parent.mkdir(parents=True, exist_ok=True)
                with path.open("x", encoding="utf-8") as stream:
                    json.dump(dict(build, blocks=output), stream, separators=(",", ":"))
                paths[setting] = digest(path)
        counters.append(dict(id=name, source_build_hashes=paths))
    meta = dict(frames=counters, complete=True, panel_sha256=digest(args.prior / "panel.json"),
                chart_snap_receipt_sha256=digest(source_path), material_receipt_sha256=digest(material_path),
                code_sha256=digest(Path(__file__)))
    (args.out / "source.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")


def score(args):
    start = perf_counter()
    source_path = args.out / "source.json"
    source = read(source_path)
    snapshot = args.prior / "panel.json"
    if not source["complete"] or source["panel_sha256"] != digest(snapshot):
        raise ValueError("Expected staged naming products")
    expected = {r["id"]: r["source_build_hashes"] for r in source["frames"]}
    before = {r["id"]: r for r in read(args.prior / "scores.json")["frames"]}
    rows = []
    for row in read(snapshot)["frames"]:
        name = row["id"]
        baseline = before[name]
        scores = baseline["scores"]["ordinary"]["wide_multiplier"] if "scores" in baseline else baseline["multiplier"]
        _, owners, visible = frame(args.root, row, row["split"])
        truth = {tuple(b["xyz_world"]): b["block_id"] for b in visible.values()}
        metrics = {}
        for setting, sha in expected[name].items():
            path = args.out / setting / (name + ".json")
            if digest(path) != sha:
                raise ValueError(f"Unexpected typed output for {name}, {setting}")
            values = fixed_score(row, read(path), owners, visible, truth, scores["registration"])
            metrics[setting] = {k: values[k] for k in ("own", "own_id", "correct", "correct_id", "extras")}
        rows.append(dict(id=name, fit_seen=baseline.get("fit_family_overlap", False), visible=len(truth), metrics=metrics))
    summary = {}
    for group, selection in (("all", rows), ("fit_disjoint", [r for r in rows if not r["fit_seen"]])):
        totals = {k: dict(sum((Counter(r["metrics"][k]) for r in selection), Counter())) for k in rows[0]["metrics"]}
        summary[group] = dict(frames=len(selection), visible=sum(r["visible"] for r in selection), totals=totals)
    output = dict(source_sha256=digest(source_path), seconds=perf_counter() - start, summary=summary, frames=rows)
    (args.out / "scores.json").write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("generate", "score"))
    for name in ("root", "prior", "snap", "material", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    args = p.parse_args()
    (generate if args.action == "generate" else score)(args)


if __name__ == "__main__":
    main()
