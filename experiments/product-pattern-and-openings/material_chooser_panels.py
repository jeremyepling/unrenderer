"""Render chart-chooser gains, visually equivalent IDs and the lost oak-log case."""

import argparse
import gzip
import json
from pathlib import Path

from material_panels import load_atlas_graphics, render
from material_track import OUT, check, read, write

from training.dataset import digest


PANEL_KINDS = {
    "appearance-gain": "Terracotta exact ID gained",
    "appearance-loss": "Oak log exact ID lost",
    "wax-alias": "Copper faces with identical sprites",
    "retain-oov": "Archived oak log retained",
}


def read_rankings(path, expected):
    check(path, expected)
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def case_kind(expected, decision, aliases):
    archived, chosen = decision["archive"], decision["logistic"]
    if archived == expected and chosen != expected:
        return "appearance-loss"
    if archived != expected and chosen == expected:
        return "wax-alias" if aliases.get(archived, archived) == aliases.get(expected, expected) else "appearance-gain"
    if archived == chosen == expected == "minecraft:oak_log" and decision["combo"] != expected:
        return "retain-oov"
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=OUT.with_name("material-fresh"))
    parser.add_argument("--chooser", type=Path, default=OUT.with_name("material-chooser") / "fresh")
    args = parser.parse_args()
    source_path = args.run / "source-receipt.json"
    source = read(source_path)
    scores = read(args.run / "scores.json")
    check(source_path, scores["source_receipt_sha256"])
    chooser_path = args.chooser / "source-receipt.json"
    chooser = read(chooser_path)
    if not chooser["complete"] or chooser["label_access"]:
        raise ValueError("Panels require the completed source-only chooser")
    check(source_path, chooser["candidate_source_sha256"])
    audit_path = args.run / "visible-vocabulary.json"
    audit = read(audit_path)
    check(source_path, audit["source_receipt_sha256"])
    check(chooser_path, audit["oov_assisted_receipts_sha256"]["chooser"])
    aliases = audit["indistinguishable_wax_pairs"]
    by_id = {row["id"]: row for row in chooser["frames"]}
    originals = {row["id"]: row for row in source["frames"]}
    candidates = {}
    for frame in scores["frames"]:
        name = frame["id"]
        ownership = args.run / "crop-ownership" / f"{name}.json"
        check(ownership, frame["crop_ownership_sha256"])
        decisions = read_rankings(args.chooser / f"{name}.json.gz", by_id[name]["predictions_sha256"])
        source_ranks = read_rankings(args.run / "source" / f"{name}.json.gz", originals[name]["source_rankings_sha256"])
        for example in read(ownership):
            if not example["winner_own"] or example["full"] < .80:
                continue
            i = example["index"]
            target = example["truth"]
            decision = decisions[i]["chart"]
            kind = case_kind(target, decision, aliases)
            if kind is None or (kind == "appearance-gain" and target != "minecraft:terracotta"):
                continue
            record = source_ranks[i]
            priority = (example["full"], record["chart"]["min_side"], name, -i)
            current = candidates.get(kind)
            if current is None or priority > current[0]:
                candidates[kind] = (priority, dict(id=name, index=i, frame=frame, record=record,
                                                  kind=PANEL_KINDS[kind], chooser=decision,
                                                  fraction=example["full"], truth=target))
    output = args.run / "chooser-panels"
    output.mkdir(exist_ok=True)
    atlas, sprites = load_atlas_graphics(source)
    panels = []
    for kind, (_, item) in sorted(candidates.items()):
        path = output / f"{kind}-{item['id']}.jpg"
        panels.append(render(item, args.run, source, atlas, sprites, path))
    write(output / "examples.json", dict(panels=panels, material_receipt_sha256=digest(source_path),
                                         chooser_receipt_sha256=digest(chooser_path), alias_audit_sha256=digest(audit_path)))
    print(f"Rendered {len(panels)} chooser cases in {output}")


if __name__ == "__main__":
    main()
