"""Score completed material candidates at frozen placement and RGB-owner coordinates."""

import argparse
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image

from material_track import FILTER, OUT, check, read, write
from material_rank import LOCAL, TEXTURED_THRESHOLD

from evaluation.training_report import trace
from training.dataset import digest, frame


FILTER_SCORES_SHA = "f9339e2ac13806b2fb861d91bb9fa6288c7cd15fdb41712574d9dbc6c5d33ef7"
CONTEXTS = ("full", "local")
CATALOGS = ("closed", "open")
ATLAS_METHODS = ("rgb_pinned", "rgb_common", "pattern", "chroma", "pattern_then_chroma")
MATCHED_METHODS = ("learned", *(catalog + "_" + arm for catalog in CATALOGS for arm in ATLAS_METHODS))
LEARNED = "learned_winner"
LEGACY = ("legacy_learned", "legacy_rgb_closed", "legacy_rgb_open")


def rankings(record):
    values = {LEARNED: record["learned"], **{arm: record["legacy"][arm[7:]] for arm in LEGACY}}
    chart = record.get("chart")
    flat = {}
    for context in CONTEXTS:
        data = chart[context] if chart else None
        if data is not None:
            flat[context] = {"learned": data["learned"], **{
                catalog + "_" + arm: data["matches"][catalog][arm]["top"]
                for catalog in CATALOGS for arm in ATLAS_METHODS}}
        for arm in MATCHED_METHODS:
            values[context + "_" + arm] = flat[context][arm] if data is not None else record["learned"]
        for method in ("rgb_common", "pattern", "pattern_then_chroma"):
            values[context + "_" + method + "_else_legacy"] = (
                flat[context]["closed_" + method] if data is not None else record["legacy"]["rgb_closed"])
    return values, flat


def top1(options, truth):
    return options[:1] == [truth]


def record_counts(counts, truth, values, reference, *, paired=True):
    counts["sample"] += 1
    prior = top1(values[reference], truth)
    for arm, options in values.items():
        current = top1(options, truth)
        counts[arm + "/top1"] += current
        counts[arm + "/top5"] += truth in options
        if len(options) < 5:
            counts[arm + "/shortlist_under5"] += 1
        if paired and arm != reference:
            counts[arm + "/gained"] += current and not prior
            counts[arm + "/lost"] += prior and not current
            counts[arm + "/pair_oracle_top1"] += current or prior


def grouped_counts(bucket, groups, truth, values, coverage, reference):
    for name in groups:
        counts = bucket[name]
        record_counts(counts, truth, values, reference)
        for catalog, supported in coverage.items():
            counts["catalog/" + catalog] += truth in supported


def exact_sample_fraction(xy, owners, face_ids):
    live = (xy >= 0).all(-1)
    x, y = xy[live].T
    return float(np.isin(owners[y, x], face_ids).mean()) if live.any() else 0.


def build_from_inputs(args, source, frame_row, reference):
    name = frame_row["id"]
    builds = Path(source["paths"]["builds"])
    build_path = builds / f"{name}.json"
    check(build_path, frame_row["adjacency_build_sha256"])
    build = read(build_path)
    if "selectors" in reference and reference["selectors"][source["selector_arm"]]["build_sha256"] != frame_row["adjacency_build_sha256"]:
        raise ValueError(f"Scoring must use the exact source-filter build: {name}")
    ranks_path = args.run / "source" / f"{name}.json.gz"
    check(ranks_path, frame_row["source_rankings_sha256"])
    with gzip.open(ranks_path, "rt", encoding="utf-8") as stream:
        choices = [json.loads(line) for line in stream]
    sample_path = args.run / "source" / f"{name}.npz"
    check(sample_path, frame_row["sample_coordinates_sha256"])
    with np.load(sample_path, allow_pickle=False) as maps:
        sample_xy = maps["xy"]
    if len(choices) != len(build["blocks"]) or len(sample_xy) != len(choices):
        raise ValueError(f"Source expectation and geometry counts differ for {name}")
    for block, choice in zip(build["blocks"], choices, strict=True):
        if (block["xyz"], block["evidence_xy"], block["block_id"]) != (
                choice["xyz"], choice["evidence_xy"], choice["learned"][0]):
            raise ValueError(f"Source ranking changed fixed learned row for {name}")
    return build, choices, sample_xy


def source_group(choices):
    labels = []
    if any(choices.endswith(suffix) for suffix in ("terracotta", "concrete")):
        labels.append("id_flat_proxy")
    if any(choices.endswith(suffix) for suffix in ("planks", "bricks", "tiles")):
        labels.append("id_textured_proxy")
    return labels


def grade_frame(args, entry, source, row, reference, coverage):
    rgb, owners, visible = frame(Path(source["paths"]["root"]), entry, entry["split"])
    build, choices, sample_xy = build_from_inputs(args, source, row, reference)
    selected = reference.get("selectors", reference)[source["selector_arm"]]
    registration = tuple(selected["registration"])
    truth = {tuple(block["xyz_world"]): block["block_id"] for block in visible.values()}
    expected_faces = defaultdict(list)
    for face_id, block in visible.items():
        expected_faces[tuple(block["xyz_world"])].append(face_id)
    traced = trace(build, owners, visible, registration)
    counts = Counter()
    groups = defaultdict(Counter)
    examples = []
    ownership = []
    for i, ((point, (own, name)), record, xy) in enumerate(zip(traced.items(), choices, sample_xy, strict=True)):
        label = truth.get(point)
        if label is None:
            continue
        global_values, matched = rankings(record)
        observed = ["coordinate"]
        if own:
            observed += ["owned", "owned/id/" + label]
        grouped_counts(groups, observed, label, global_values, coverage, LEARNED)
        if "chart" not in record:
            continue
        face_ids = expected_faces[point]
        full_fraction = exact_sample_fraction(xy, owners, face_ids)
        local_fraction = exact_sample_fraction(xy[LOCAL], owners, face_ids)
        ownership.append(dict(index=i, winner_own=own, truth=label, full=full_fraction, local=local_fraction))
        counts["fixed_chart_correct_position"] += 1
        for context, fraction in (("full", full_fraction), ("local", local_fraction)):
            values = {LEARNED: record["learned"], **matched[context]}
            texture = "textured" if record["chart"][context]["luma_std"] >= TEXTURED_THRESHOLD else "flat"
            names = [context + "/coordinate", context + "/coordinate/" + texture]
            if record["chart"].get("expanded"):
                names.append(context + "/expanded_coordinate")
            if own:
                names.extend((context + "/owned", context + "/owned/" + texture))
                if record["chart"].get("expanded"):
                    names.append(context + "/expanded_owned")
                names.extend(context + "/owned/" + item for item in source_group(label))
                names.append(context + "/owned/" + ("learned_catalog" if label in coverage["learned"] else "learned_oov"))
                names.append(context + "/owned/id/" + label)
            if fraction >= .8:
                names.extend((context + "/80pct_own_samples", context + "/80pct_own_samples/" + texture))
                if own:
                    names.append(context + "/owned_and_80pct_own_samples")
            else:
                names.append(context + "/below80pct_own_samples")
            grouped_counts(groups, names, label, values, coverage, LEARNED)
            for catalog in CATALOGS:
                comparator = catalog + "_rgb_common"
                controlled = {name: result for name, result in values.items() if name.startswith(catalog + "_")}
                for variant in names:
                    record_counts(groups[variant + "/vs_" + comparator], label, controlled, comparator)
        if own:
            full = matched["full"]
            control = full["closed_rgb_common"]
            pattern = full["closed_pattern_then_chroma"]
            effect = int(top1(pattern, label)) - int(top1(control, label))
            if effect and full_fraction >= .8:
                examples.append(dict(index=i, xyz=point, expected_id=label, source_owned_fraction=full_fraction,
                                     effect=effect, luma_std=record["chart"]["full"]["luma_std"]))
    correct = groups["coordinate"]["sample"]
    own = groups["owned"]["sample"]
    base_id = groups["coordinate"][LEARNED + "/top1"]
    own_id = groups["owned"][LEARNED + "/top1"]
    observed = dict(visible=len(truth), outputs=len(choices), correct=correct,
                    extras=len(choices) - correct, missing=len(truth) - correct, own=own,
                    correct_id=base_id, own_id=own_id, chart_covered=row["chart_covered"], **counts)
    for key in ("correct", "missing", "extras", "correct_id", "own", "own_id"):
        if selected[key] != observed[key]:
            raise ValueError(f"Fixed-build baseline score differs for {entry['id']}: {key}")
    ownership_path = args.run / "crop-ownership" / (entry["id"] + ".json")
    write(ownership_path, ownership)
    return dict(id=entry["id"], family=entry["family"], split=entry["split"], registration=registration,
                fit_family_overlap=reference.get("fit_family_overlap", False), placement=observed,
                examples=examples, crop_ownership_sha256=digest(ownership_path), counts=groups)


def summarize(rows):
    counts = defaultdict(Counter)
    placement = Counter()
    for row in rows:
        placement.update(row["placement"])
        for context, sums in row["counts"].items():
            counts[context].update(sums)
    denom = placement["visible"] + placement["outputs"]
    typed_f1 = {arm[:-5]: 2 * value / denom for arm, value in counts["coordinate"].items()
                if arm.endswith("/top1")}
    own_exact_rates = {arm[:-5]: value / placement["visible"] for arm, value in counts["owned"].items()
                       if arm.endswith("/top1")}
    return dict(frames=len(rows), placement=placement, counts=counts, typed_f1=typed_f1,
                own_exact_rates=own_exact_rates)


def grade(args):
    start = perf_counter()
    receipt_path = args.run / "source-receipt.json"
    source = read(receipt_path)
    if not source["complete"] or source["smoke_prefix"] is not None or source["label_access"]:
        raise ValueError("The complete source-only frozen ranking is required before scoring")
    panel = Path(source["paths"]["panel"])
    check(panel, source["panel_sha256"])
    if args.reference == FILTER / "scores.json":
        check(args.reference, FILTER_SCORES_SHA)
    entries = read(panel)["frames"]
    references = {row["id"]: row for row in read(args.reference)["frames"]}
    sources = {row["id"]: row for row in source["frames"]}
    if sources.keys() != references.keys() or sources.keys() != {row["id"] for row in entries}:
        raise ValueError("The scored frames must match both the source freeze and reference alignment")
    (args.run / "crop-ownership").mkdir(exist_ok=True)
    metadata = Path(source["paths"]["atlas"]) / "atlas.json"
    check(metadata, source["atlas"]["metadata_sha256"])
    sprites = set(source["atlas_assets"])
    opened = {name for row in read(metadata)["textures"] if row["id"] in sprites for name in row["face_blocks"]}
    learned = set(source["learned_vocabulary"])
    coverage = dict(learned=learned, atlas_closed=learned & opened, atlas_open=opened)
    if any(len(coverage[arm]) != count for arm, count in source["catalog_counts"].items()):
        raise ValueError("The atlas scorer coverage differs from source rankings")
    rows = []
    for entry in entries:
        name = entry["id"]
        row = grade_frame(args, entry, source, sources[name], references[name], coverage)
        rows.append(row)
        print(f"{len(rows)}/{len(entries)} {name}: {row['placement']['own']} exact photographic positions", flush=True)
    summaries = {"all": summarize(rows),
                 "fit_disjoint": summarize([row for row in rows if not row["fit_family_overlap"]]),
                 "fit_seen": summarize([row for row in rows if row["fit_family_overlap"]])}
    filename = "scores.json"
    write(args.run / filename, dict(
        score_seconds=perf_counter() - start, scoring_code_sha256=digest(Path(__file__)),
        source_receipt_sha256=digest(receipt_path), reference_registration_sha256=digest(args.reference),
        policy="Single saved exact integer registration per frame; output positions and winning evidence pixels fixed. "
               "For all-output chart policies, retain learned list if no source chart passes. For chart-only scores, restrict "
               "to the same source-supported cells and compare matched crops. Ownership is winner patch first-hit from the "
               "visible reference and the exact same registered coordinate.",
        summaries=summaries, frames=rows))
    for group, result in summaries.items():
        print(group, result["placement"], flush=True)
        for arm, value in result["typed_f1"].items():
            print(f"  {arm}: {value:.4f}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=OUT)
    parser.add_argument("--reference", type=Path, default=FILTER / "scores.json")
    grade(parser.parse_args())


if __name__ == "__main__":
    main()
