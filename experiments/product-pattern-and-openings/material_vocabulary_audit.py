"""Count material-vocabulary coverage for all visible blocks after source rankings freeze."""

import argparse
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path

from material_track import OUT, check, read, write

from evaluation.training_report import trace
from training.dataset import digest, frame


def coverage(counts, supported):
    missing = {name: count for name, count in counts.items() if name not in supported}
    return dict(catalog_ids=len(supported), unseen_ids=len(missing), unseen_blocks=sum(missing.values()), unseen=missing)


def read_predictions(directory, name, expected):
    path = directory / f"{name}.json.gz"
    check(path, expected)
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def indistinguishable_wax_pairs(atlas):
    sprites = defaultdict(set)
    for row in atlas["textures"]:
        for block in row["face_blocks"]:
            sprites[block].add(row["id"])
    seen = {}
    for name, art in sprites.items():
        prefix = "minecraft:waxed_"
        if name.startswith(prefix):
            plain = "minecraft:" + name.removeprefix(prefix)
            if art == sprites.get(plain):
                seen[name] = plain
    return seen


def count_visual_equivalence(out, aliases, expected, choice):
    target = aliases.get(expected, expected)
    visual_hit = {method: aliases.get(name, name) == target for method, name in choice.items()}
    out["sample"] += 1
    for method, good in visual_hit.items():
        out[method + "/exact"] += choice[method] == expected
        out[method + "/same_sprite_family"] += good
        if method != "archive":
            out[method + "/gained_vs_archive"] += good and not visual_hit["archive"]
            out[method + "/lost_vs_archive"] += visual_hit["archive"] and not good
    out["archive_combo_pair_oracle"] += visual_hit["archive"] or visual_hit["combo"]


def frozen_audit_inputs(args, receipt_path):
    main_scores = args.run / "scores.json"
    source = read(main_scores)
    check(receipt_path, source["source_receipt_sha256"])
    forecast = args.chooser / "source-receipt.json"
    chooser = read(forecast)
    check(receipt_path, chooser["candidate_source_sha256"])
    if not chooser["complete"] or chooser["label_access"] or chooser["scores_used"]:
        raise ValueError("Require frozen source-only chooser predictions")
    index = read(args.full_cube_catalog)
    result = {name: {row["id"]: row for row in rows}
              for name, rows in (("scores", source["frames"]), ("chooser", chooser["frames"]),
                                 ("cube", index["frames"]))}
    return result, dict(scores=digest(main_scores), chooser=digest(forecast), cube=digest(args.full_cube_catalog))


def matched_details(args, source, build_row, owners, first_hit, inputs, learned, aliases):
    build = Path(source["paths"]["builds"]) / (build_row["id"] + ".json")
    check(build, build_row["adjacency_build_sha256"])
    traced = trace(read(build), owners, first_hit, inputs["scores"]["registration"])
    visible = {tuple(block["xyz_world"]): block["block_id"] for block in first_hit.values()}
    name = build_row["id"]
    measured = read_predictions(args.run / "source", name, build_row["source_rankings_sha256"])
    chosen = read_predictions(args.chooser, name, inputs["chooser"]["predictions_sha256"])
    cubes = {row["index"]: row for row in read_predictions(args.full_cube_catalog.parent / "source", name,
                                                          inputs["cube"]["source_ranks_sha256"])}
    report = defaultdict(Counter)
    visual = defaultdict(Counter)
    for i, ((position, (own, learned_winner)), record, choice) in enumerate(zip(traced.items(), measured, chosen, strict=True)):
        expected = visible.get(position)
        if not expected:
            continue
        chart = record.get("chart")
        if chart:
            count_visual_equivalence(visual["chart_correct_coordinates"], aliases, expected, choice["chart"])
            if own:
                count_visual_equivalence(visual["chart_photographed"], aliases, expected, choice["chart"])
        if expected in learned:
            continue
        count = report[expected]
        count["correct_coordinate"] += 1
        count["photographed"] += own
        count["chart_correct_coordinate"] += chart is not None
        count["chart_photographed"] += own and chart is not None
        if chart is None:
            continue
        if (choice["xyz"], choice["evidence_xy"], choice["learned"]) != (record["xyz"], record["evidence_xy"], learned_winner):
            raise ValueError("OOV audit chart, fixed build, and chooser source rows disagree")
        matches = chart["full"]["matches"]["open"]
        combo = cubes[i]["all"]["pattern_then_chroma"]
        options = {"learned": [learned_winner], "archive": [choice["chart"]["archive"]],
                   "chooser": [choice["chart"]["logistic"]], "open_rgb": matches["rgb_common"]["top"],
                   "open_combo": matches["pattern_then_chroma"]["top"], "full_cube_combo": combo["top"],
                   "full_cube_rgb": cubes[i]["all"]["rgb"]["top"]}
        for arm, ranks in options.items():
            count[arm + "/chart_coordinate_top1"] += ranks[:1] == [expected]
            if own:
                count[arm + "/chart_photographed_top1"] += ranks[:1] == [expected]
                count[arm + "/chart_photographed_top5"] += expected in ranks
        if own:
            count["full_cube_combo/chart_photographed_top_sprite_alias"] += expected in combo["aliases"]
    return report, visual


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=OUT)
    parser.add_argument("--full-cube-catalog", type=Path)
    parser.add_argument("--chooser", type=Path, help="Also score captured learned-vocabulary misses on fixed placements.")
    args = parser.parse_args()
    if args.chooser and not args.full_cube_catalog:
        parser.error("OOV placement detail requires the frozen full-cube catalog rankings")
    receipt_path = args.run / "source-receipt.json"
    source = read(receipt_path)
    if not source["complete"] or source["label_access"] or source["smoke_prefix"] is not None:
        raise ValueError("Material predictions must be complete before visible-vocabulary scoring")
    panel_path = Path(source["paths"]["panel"])
    check(panel_path, source["panel_sha256"])
    entries = read(panel_path)["frames"]
    if {entry["id"] for entry in entries} != {row["id"] for row in source["frames"]}:
        raise ValueError("Vocabulary audit and source rankings must share the exact frames")
    atlas_json = Path(source["paths"]["atlas"]) / "atlas.json"
    check(atlas_json, source["atlas"]["metadata_sha256"])
    atlas_meta = read(atlas_json)
    aliases = indistinguishable_wax_pairs(atlas_meta)
    atlas_assets = set(source["atlas_assets"])
    open_ids = {block_id for row in atlas_meta["textures"] if row["id"] in atlas_assets
                for block_id in row["face_blocks"]}
    learned = set(source["learned_vocabulary"])
    catalogs = dict(learned=learned, open_atlas=open_ids, closed_atlas=open_ids & learned)
    full_cube_receipt_sha = None
    if args.full_cube_catalog is not None:
        cube = read(args.full_cube_catalog)
        if not cube["complete"] or cube["label_access"]:
            raise ValueError("Expected an independently frozen full-cube atlas"
                             " ranking before counting its vocabulary")
        check(receipt_path, cube["frozen_source_sha256"])
        catalogs["opaque_full_cube"] = set(cube["catalog_supported"]["all"])
        full_cube_receipt_sha = digest(args.full_cube_catalog)
    counts = Counter()
    rows = []
    by_id = {row["id"]: row for row in source["frames"]}
    oov = defaultdict(Counter)
    alias_totals = defaultdict(Counter)
    inputs, input_hashes = frozen_audit_inputs(args, receipt_path) if args.chooser else ({}, {})
    for entry in entries:
        _, owners, first_hit = frame(Path(source["paths"]["root"]), entry, entry["split"])
        blocks = {tuple(block["xyz_world"]): block["block_id"] for block in first_hit.values()}
        if len(blocks) != entry["visible_blocks"]:
            raise ValueError("Visible first-hit block count differs from the panel")
        frame_counts = Counter(blocks.values())
        counts.update(frame_counts)
        name = entry["id"]
        details, visual = {}, {}
        if args.chooser:
            frozen = {key: row[name] for key, row in inputs.items()}
            details, visual = matched_details(args, source, by_id[name], owners, first_hit, frozen, learned, aliases)
            for material, stats in details.items():
                oov[material].update(stats)
            for scope, stats in visual.items():
                alias_totals[scope].update(stats)
        rows.append(dict(id=name, own_visible_blocks=len(blocks), id_counts=frame_counts,
                         oov_placement=details, wax_alias_handled=visual))
    write(args.run / "visible-vocabulary.json", dict(
        scorer_sha256=digest(Path(__file__)), source_receipt_sha256=digest(receipt_path),
        panel_sha256=source["panel_sha256"], full_cube_receipt_sha256=full_cube_receipt_sha,
        frame_count=len(rows), unique_visible_ids=len(counts), visible_blocks=sum(counts.values()),
        catalogs={key: coverage(counts, names) for key, names in catalogs.items()},
        glazed_ids={name: n for name, n in counts.items() if name.endswith("_glazed_terracotta")},
        visible_id_counts=counts, oov_placement=oov, oov_assisted_receipts_sha256=input_hashes,
        indistinguishable_wax_pairs=aliases, wax_alias_handled=alias_totals, frames=rows))


if __name__ == "__main__":
    main()
