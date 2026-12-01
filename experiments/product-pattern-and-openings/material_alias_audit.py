"""Audit open-atlas aliases and replay frozen source-only rank fusion policies."""
import argparse
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path
from time import perf_counter

from training.dataset import digest, frame
from evaluation.training_report import trace


ARMS = ("learned", "legacy", "closed_pattern", "open_pattern", "alias_closed", "alias_learned",
        "fusion", "open_when_agree")
FUSION = {"full_open": 1, "local_open": .35, "full_closed": .65, "learned_same_grid": .40, "legacy": .15}


def read(path):
    return json.loads(path.read_bytes())


def ranking(chart, preset, catalog):
    return chart[preset]["matches"][catalog]["pattern_then_chroma"]


def choose(row, assets, associations, vocabulary):
    learned = row["learned"][0]
    legacy = row["legacy"]["rgb_closed"]
    base = {arm: legacy[0] for arm in ARMS}
    base["learned"] = learned
    chart = row.get("chart")
    if chart is None:
        return base, None
    closed = ranking(chart, "full", "closed")
    wide = ranking(chart, "full", "open")
    local = ranking(chart, "local", "open")
    closed_pick = closed["top"][0]
    open_pick = wide["top"][0]
    sprite = assets[wide["sprite"][0][0]]
    alias = associations[sprite]
    # Change the ID only where the selected sprite supports that candidate ID.
    closed_tokens = [name for name in closed["top"] if name in alias]
    learned_tokens = [name for name in chart["full"]["learned"] if name in alias]
    base.update(closed_pattern=closed_pick, open_pattern=open_pick,
                alias_closed=next(iter(closed_tokens + learned_tokens), open_pick),
                alias_learned=next(iter(learned_tokens + closed_tokens), open_pick))
    opinions = {"full_open": wide["top"], "local_open": local["top"], "full_closed": closed["top"],
                "learned_same_grid": chart["full"]["learned"], "legacy": legacy}
    evidence = Counter()
    for name, items in opinions.items():
        for i, block in enumerate(items):
            evidence[block] += FUSION[name] / (i + 1)
    base["fusion"] = min(evidence, key=lambda block: (-evidence[block], block))
    use_open = (open_pick == local["top"][0] and wide["cost"][0] < .70 * closed["cost"][0]
                and open_pick not in vocabulary)
    base["open_when_agree"] = open_pick if use_open else closed_pick
    return base, sprite


def source(args):
    start = perf_counter()
    receipt_path = args.material / "source-receipt.json"
    receipt = read(receipt_path)
    if not receipt["complete"] or receipt["label_access"] or receipt["panel_sha256"] != digest(args.panel):
        raise ValueError("Expected the matching source material run")
    atlas = read(args.atlas / "atlas.json")
    if digest(args.atlas / "atlas.json") != receipt["atlas"]["metadata_sha256"]:
        raise ValueError("Unexpected same-version atlas")
    assets = receipt["atlas_assets"]
    associations = {row["id"]: frozenset(row["face_blocks"]) for row in atlas["textures"]}
    vocabulary = frozenset(receipt["learned_vocabulary"])
    args.out.mkdir(parents=True, exist_ok=False)
    rows = []
    for entry in receipt["frames"]:
        name = entry["id"]
        path = args.material / "source" / (name + ".json.gz")
        if digest(path) != entry["source_rankings_sha256"]:
            raise ValueError(f"Rank packet changed for {name}")
        target = args.out / path.name
        with gzip.open(path, "rt", encoding="utf-8") as inp, gzip.open(target, "wt", encoding="utf-8") as out:
            for line in inp:
                block = json.loads(line)
                predictions, sprite = choose(block, assets, associations, vocabulary)
                out.write(json.dumps(dict(xyz=block["xyz"], evidence_xy=block["evidence_xy"],
                                          sprite=sprite, predictions=predictions), separators=(",", ":")) + "\n")
        rows.append(dict(id=name, sha256=digest(target), build_sha256=entry["adjacency_build_sha256"]))
    result = dict(label_access=False, code_sha256=digest(Path(__file__)), panel_sha256=digest(args.panel),
                  material_source_sha256=digest(receipt_path), atlas_sha256=digest(args.atlas / "atlas.json"),
                  fusion=FUSION, aliases="Sprite face_blocks from pinned atlas.",
                  arms=ARMS, frames=rows, seconds=perf_counter()-start)
    (args.out / "source-receipt.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


def score(args):
    start = perf_counter()
    source_path = args.out / "source-receipt.json"
    staged = read(source_path)
    if staged["label_access"] or staged["panel_sha256"] != digest(args.panel):
        raise ValueError("Expected matching source-only decisions")
    material = read(args.material / "source-receipt.json")
    vocabulary = set(material["learned_vocabulary"])
    frames = {row["id"]: row for row in staged["frames"]}
    geometry = {row["id"]: row for row in read(args.geometry_scores)["frames"]}
    textures = {r["id"]: r["face_blocks"] for r in read(args.atlas / "atlas.json")["textures"]}
    results = []
    for row in read(args.panel)["frames"]:
        name = row["id"]
        frame_scores = geometry[name]
        score_row = frame_scores["scores"]["ordinary"]["wide_multiplier"] if "scores" in frame_scores else frame_scores["multiplier"]
        shift = score_row["registration"]
        _, owners, visible = frame(args.root, row, row["split"])
        truth = {tuple(b["xyz_world"]): b["block_id"] for b in visible.values()}
        build_path = args.builds / (name + ".json")
        path = args.out / (name + ".json.gz")
        if (digest(build_path), digest(path)) != (frames[name]["build_sha256"], frames[name]["sha256"]):
            raise ValueError(f"Frozen prediction hash differs for {name}")
        build = read(build_path)
        traced = trace(build, owners, visible, shift)
        buckets = defaultdict(Counter)
        with gzip.open(path, "rt", encoding="utf-8") as stream:
            for line in stream:
                record = json.loads(line)
                coordinate = tuple(a+b for a,b in zip(record["xyz"],shift,strict=True))
                if coordinate not in truth:
                    continue
                block_id = truth[coordinate]
                own = traced[coordinate][0]
                keys = ["coordinate"]
                if own:
                    keys.append("owned")
                if record["sprite"]:
                    keys.extend(key+"/chart" for key in keys[:])
                if block_id not in vocabulary:
                    keys.extend(key+"/outside_vocab" for key in keys[:])
                for key in keys:
                    bucket = buckets[key]
                    bucket["denominator"] += 1
                    for arm, guess in record["predictions"].items():
                        bucket[arm] += int(guess == block_id)
                    if record["sprite"]:
                        open_token = record["predictions"]["open_pattern"]
                        if open_token != block_id:
                            bucket["wrong_open_sprite_also_lists_true_id"] += int(block_id in textures[record["sprite"]])
        results.append(dict(id=name, fit_seen=frame_scores.get("fit_family_overlap", False), counts=buckets))
    summaries = {}
    for group, rows in (("all",results),("fit_disjoint",[r for r in results if not r["fit_seen"]])):
        summary = defaultdict(Counter)
        for row in rows:
            for key, counts in row["counts"].items():
                summary[key].update(counts)
        summaries[group] = dict(frames=len(rows), counts=summary)
    result = dict(summary=summaries, code_sha256=digest(Path(__file__)), source_receipt_sha256=digest(source_path),
                  scoring_seconds=perf_counter()-start, rows=results)
    (args.out / "scores.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summaries, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("source", "score"))
    for field in ("root", "panel", "atlas", "material", "geometry-scores", "builds", "out"):
        parser.add_argument("--" + field, type=Path, required=True)
    args = parser.parse_args()
    (source if args.action == "source" else score)(args)


if __name__ == "__main__":
    main()
