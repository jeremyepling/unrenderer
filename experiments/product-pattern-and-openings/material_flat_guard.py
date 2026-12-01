"""Replay a prespecified grayscale fallback for low-contrast rectified faces."""

import argparse
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path
from time import perf_counter

from evaluation.training_report import trace
from material_rank import TEXTURED_THRESHOLD
from material_track import check, read, write
from training.dataset import digest, frame


ARMS = ("learned", "rgb", "pattern", "pattern_then_chroma", "flat_pattern")
POLICY = (
    "Prespecified source rule: on the existing chart's full crop of luma standard deviation below 0.035, "
    "use the same closed grayscale/edge rank instead of the current chroma fallback. Otherwise leave the "
    "combined scorer unchanged. All atlas arms share the legacy local RGB fallback outside charts."
)


def source(args):
    started = perf_counter()
    receipt_path = args.run / "source-receipt.json"
    receipt = read(receipt_path)
    if not receipt["complete"] or receipt["label_access"]:
        raise ValueError("Require complete source-only material ranking")
    args.out.mkdir(parents=True, exist_ok=False)
    frames = []
    for row in receipt["frames"]:
        name = row["id"]
        ranks = args.run / "source" / f"{name}.json.gz"
        check(ranks, row["source_rankings_sha256"])
        target = args.out / f"{name}.json.gz"
        with gzip.open(ranks, "rt", encoding="utf-8") as stream, gzip.open(target, "wt", encoding="utf-8") as output:
            for position in stream:
                item = json.loads(position)
                chart = item.get("chart")
                group = "no_chart"
                baseline = item["legacy"]["rgb_closed"][0]
                rgb = pattern = combo = baseline
                if chart:
                    full = chart["full"]
                    group = "flat" if full["luma_std"] < TEXTURED_THRESHOLD else "textured"
                    matched = full["matches"]["closed"]
                    rgb, pattern, combo = (matched[arm]["top"][0] for arm in ("rgb_common", "pattern", "pattern_then_chroma"))
                names = [item["learned"][0], rgb, pattern, combo, pattern if group == "flat" else combo]
                output.write(json.dumps(dict(xyz=item["xyz"], evidence_xy=item["evidence_xy"], group=group,
                                             names=names), separators=(",", ":")) + "\n")
        frames.append(dict(id=name, build_sha256=row["adjacency_build_sha256"], prediction_sha256=digest(target)))
    write(args.out / "source-receipt.json", dict(complete=True, label_access=False, policy=POLICY, arms=ARMS,
                                                parent_sha256=digest(receipt_path), panel_sha256=receipt["panel_sha256"],
                                                code_sha256=digest(Path(__file__)), frames=frames,
                                                seconds=perf_counter() - started))


def grade(args):
    start = perf_counter()
    receipt_path = args.out / "source-receipt.json"
    source = read(receipt_path)
    check(args.run / "source-receipt.json", source["parent_sha256"])
    check(args.panel / "panel.json", source["panel_sha256"])
    if not source["complete"] or source["label_access"] or source["arms"] != list(ARMS):
        raise ValueError("Require complete matching predictions before scoring")
    cases = {row["id"]: row for row in source["frames"]}
    refs = {row["id"]: row["adjacency"] for row in read(args.panel / "scores.json")["frames"]}
    data = read(args.run / "source-receipt.json")["paths"]
    frames = []
    for entry in read(args.panel / "panel.json")["frames"]:
        name = entry["id"]
        case = cases[name]
        roster_path = Path(data["builds"]) / (name + ".json")
        predictions = args.out / (name + ".json.gz")
        check(roster_path, case["build_sha256"])
        check(predictions, case["prediction_sha256"])
        build = read(roster_path)
        counts = defaultdict(Counter)
        changed = defaultdict(Counter)
        _, owners, faces = frame(Path(data["root"]), entry, entry["split"])
        visible = {tuple(block["xyz_world"]): block["block_id"] for block in faces.values()}
        registered = trace(build, owners, faces, refs[name]["registration"])
        with gzip.open(predictions, "rt", encoding="utf-8") as stream:
            rows = (json.loads(line) for line in stream)
            for (point, (owned, learned)), block, row in zip(registered.items(), build["blocks"], rows, strict=True):
                if (row["xyz"], row["evidence_xy"], row["names"][0]) != (block["xyz"], block["evidence_xy"], learned):
                    raise ValueError(f"Frozen placements disagree on {name}")
                if point not in visible:
                    continue
                scopes = ["positions"]
                if owned:
                    scopes.extend(("photographed", "photographed/" + row["group"]))
                    if row["group"] != "no_chart":
                        scopes.append("photographed/chart")
                hit = dict(zip(ARMS, (guess == visible[point] for guess in row["names"]), strict=True))
                gain = hit["flat_pattern"] and not hit["pattern_then_chroma"]
                loss = hit["pattern_then_chroma"] and not hit["flat_pattern"]
                if owned and (gain or loss):
                    changed["gained" if gain else "lost"][visible[point]] += 1
                for scope in scopes:
                    bucket = counts[scope]
                    bucket["sample"] += 1
                    bucket.update(hit)
                    bucket["guard_gain"] += gain
                    bucket["guard_loss"] += loss
        if [counts[scope][key] for scope, key in (("positions", "sample"), ("positions", "learned"),
                                                ("photographed", "sample"), ("photographed", "learned"))] != [
                refs[name][key] for key in ("correct", "correct_id", "own", "own_id")]:
            raise ValueError(f"Saved baseline failed to replay on {name}")
        frames.append(dict(id=name, family=entry["family"], visible=len(visible), outputs=len(build["blocks"]),
                           counts=counts, changed_photographed_ids=changed))
    groups = defaultdict(Counter)
    for row in frames:
        for scope, counts in row["counts"].items():
            groups[scope].update(counts)
    value = dict(policy=POLICY, source_sha256=digest(receipt_path), panel_sha256=source["panel_sha256"],
                 reference_sha256=digest(args.panel / "scores.json"), frames=frames, groups=groups,
                 score_seconds=perf_counter() - start)
    write(args.out / "scores.json", value)
    print(json.dumps(groups, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("source", "grade"))
    for option in ("run", "panel", "out"):
        parser.add_argument("--" + option, type=Path, required=True)
    args = parser.parse_args()
    (source if args.action == "source" else grade)(args)


if __name__ == "__main__":
    main()
