"""Compare complete saved builds under the same emitted-roster heading rule."""

import argparse
from collections import Counter
import json
from pathlib import Path
from time import perf_counter

from yaw import METRICS, ROTATIONS, assess, cohort, digest, frame, read, summarize, TIERS, verified


HYBRID_ARMS = {
    "extra-faces": "Historical hybrid, extra faces",
    "extra-faces-gray-guard": "Historical hybrid, grayscale guard",
    "same-crop-broad-atlas": "Historical hybrid, same-crop broad atlas",
}
RGB_ARMS = {"old-rgb": "Old product RGB", "v2-native": "V2 native RGB"}
NAMES = {**RGB_ARMS, **HYBRID_ARMS}
POLICY = ("Select an upright quarter-turn and integer translation by maximum coordinate overlap on each "
          "method's emitted build. Ties prefer 0, +90, -90, then 180 degrees and the original lexicographic "
          "translation tie rule. One alignment serves all three identical hybrid rosters.")


def identity(build):
    return [(tuple(row["xyz"]), tuple(row["evidence_xy"])) for row in build["blocks"]]


def score_frame(args, entry, source, heading, historical):
    _, owners, visible = frame(args.root, entry, "validation")
    truth = {tuple(b["xyz_world"]): b["block_id"] for b in visible.values()}
    name = entry["id"]
    builds = {arm: verified(args.hybrid / "source" / arm / f"{name}.json", source["builds"][arm])
              for arm in HYBRID_ARMS}
    extra_faces = builds["extra-faces"]
    roster = identity(extra_faces)
    if any(roster != identity(build) for build in builds.values()):
        raise ValueError(f"Material arms differ in emitted cells or witnesses: {name}")
    variants = [assess(extra_faces, extra_faces, owners, visible, truth, angle) for angle in ROTATIONS]
    strongest = max(variants, key=lambda row: row["correct"])
    armed = {arm: dict(translation=heading["arms"][arm]["candidates"][0],
                      yaw=heading["arms"][arm]["chosen"],
                      build_sha256=heading["arms"][arm]["build_sha256"]) for arm in RGB_ARMS}
    for arm, build in builds.items():
        zero = assess(build, build, owners, visible, truth, 0)
        chosen = assess(build, build, owners, visible, truth, strongest["rotation"])
        if any(chosen[key] != strongest[key] for key in ("correct", "own", "extras", "shift")):
            raise ValueError(f"Shared emitted roster changed alignment: {name}")
        existing_name = {"extra-faces": "V1 hybrid, extra faces",
                         "extra-faces-gray-guard": "V1 hybrid, extra faces + grayscale guard",
                         "same-crop-broad-atlas": "V1 hybrid, same-crop broad atlas"}[arm]
        old = historical["arms"][existing_name]
        if chosen["visible"] != old["visible"] or chosen["output"] != old["output"]:
            raise ValueError(f"Historical denominator changed: {name}")
        armed[arm] = dict(translation=zero, yaw=chosen, historical_parent={key: old[key] for key in METRICS},
                         build_sha256=source["builds"][arm])
    return dict(id=name, family=entry["family"], tier=entry["tier"], arms=armed,
                hybrid_candidates=variants)


def aggregate(rows):
    def collapse(arm, policy):
        selected = [row["arms"][arm][policy] for row in rows]
        counts = dict(summarize(selected),
                      **{key: sum(row[key] for row in selected) for key in ("visible", "output")})
        if policy != "historical_parent":
            counts["rotation_counts"] = Counter(str(row["rotation"]) for row in selected)
        return counts
    arms = {arm: {policy: collapse(arm, policy) for policy in ("translation", "yaw")} for arm in NAMES}
    for arm in HYBRID_ARMS:
        arms[arm]["historical_parent"] = collapse(arm, "historical_parent")
    return arms


def render(receipt):
    yield "# Complete pipeline comparison with upright alignment"
    yield ""
    yield POLICY
    yield ""
    yield ("The hybrid uses the already-filtered published experiment roster for this alignment. The direct RGB readers "
           "also align their saved outputs. Rotation acts on coordinates, with the original predicted block ID and winning "
           "image sample at each cell. These scores use relative geometry and exact IDs. A directional-state export would "
           "also require consistent state rotation.")
    yield ""
    for title, arms in receipt["summary"].items():
        yield f"## {title}"
        yield ""
        yield "| Method | Alignment | Visible | Positions | Position + ID | Photographed positions | Photographed position + ID | Extras | Turns (0°, +90°, −90°, 180°) |"
        yield "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |"
        for arm, methods in arms.items():
            for policy, counts in methods.items():
                alignment = {"translation": "Emitted translation", "yaw": "Emitted turns + translation",
                             "historical_parent": "Historical unfiltered parent translation"}[policy]
                stats = " | ".join(f"{counts[key]:,}" for key in ("visible", "correct", "correct_id", "own", "own_id", "extras"))
                turns = (", ".join(str(counts["rotation_counts"].get(str(angle), 0)) for angle in ROTATIONS)
                         if policy != "historical_parent" else "—")
                yield f"| {NAMES[arm]} | {alignment} | {stats} | {turns} |"
        yield ""
    yield "[Summary and provenance](relative-pipeline-summary.json)"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "validation", "hybrid", "yaw", "out"):
        parser.add_argument(f"--{key}", required=True, type=Path)
    args = parser.parse_args()
    tick = perf_counter()
    validation_sha = digest(args.validation)
    source_path, historic_path = (args.hybrid / name for name in ("source/receipt.json", "report/scores.json"))
    headings_path = args.yaw / "scores.json"
    source, history, headings = map(read, (source_path, historic_path, headings_path))
    if (not source["complete"] or source["label_access"]
            or history["source_receipt_sha256"] != digest(source_path)
            or history["manifest_sha256"] != validation_sha or headings["validation_sha256"] != validation_sha
            or headings["rotations"] != list(ROTATIONS)):
        raise ValueError("Expected frozen complete V2 output receipts")
    entries = cohort(args.root, args.validation, "validation")
    source_by_id, history_by_id, heading_by_id = (
        {row["id"]: row for row in receipt["frames"]} for receipt in (source, history, headings))
    ids = {row["id"] for row in entries}
    if len(ids) != 108 or ids != source_by_id.keys() or ids != history_by_id.keys() or ids != heading_by_id.keys():
        raise ValueError("The emitted build inputs cover different cohorts")
    args.out.mkdir(parents=True, exist_ok=False)
    rows = [score_frame(args, entry, source_by_id[entry["id"]], heading_by_id[entry["id"]],
                        history_by_id[entry["id"]]) for entry in entries]
    scopes = {"All tiers": rows, **{title: [row for row in rows if row["tier"] == tier]
                                 for tier, title in TIERS.items()}}
    receipt = dict(validation_sha256=validation_sha, hybrid_source_sha256=digest(source_path),
                   historical_scores_sha256=digest(historic_path), headings_scores_sha256=digest(headings_path),
                   scorer_sha256=digest(Path(__file__)), device="cpu", policy=POLICY, rotations=ROTATIONS,
                   images=len(rows), families=len({row["family"] for row in rows}),
                   verified_hybrid_build_files=len(rows)*len(HYBRID_ARMS),
                   summary={scope: aggregate(part) for scope, part in scopes.items()},
                   seconds=perf_counter()-tick)
    (args.out / "scores.json").write_text(json.dumps(dict(receipt, frames=rows), indent=2) + "\n", encoding="utf-8")
    (args.out / "relative-pipeline-summary.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    (args.out / "YAW_PIPELINE.md").write_text("\n".join(render(receipt)) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
