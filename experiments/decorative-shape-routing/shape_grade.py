"""Grade identical source rosters using visible positions, IDs and first-hit ownership."""

import argparse
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image

from evaluation.score import score
from training.dataset import digest, frame
from shape_cue import ARMS
from shape_source import MANIFESTS, PRIOR, REPO, catalog, check, manifest, read, write


def predicted_geometry(name, classes):
    """Use only predicted ID model metadata to label the kind of an extra."""
    kind = classes[name]
    if kind == "full":
        return "full_cube"
    if kind != "partial":
        return kind
    block = name.split(":")[-1]
    for suffix, geometry in (
        ("fence_gate", "fence_gate"), ("fence", "fence"), ("slab", "slab"), ("stairs", "stair"),
        ("trapdoor", "trapdoor"), ("door", "door"), ("pane", "pane"), ("wall", "wall"),
    ):
        if block == suffix or block.endswith("_" + suffix):
            return geometry
    return "partial_other"


def grade_match(out, row, truth, styles, photographed, confirmed_crops):
    name = truth["block_id"]
    state_shape = "full" if truth["geometry_kind"] == "full_cube" else "partial"
    excluded = row["hard_excludes"]
    baseline_correct = row["predictions"][0] == name
    catalog_kind = styles.get(name)
    out["exact_position"] += 1
    out["photographed_exact_position"] += photographed
    out["catalog_supported_position"] += catalog_kind is not None
    out["catalog_supported_photographed_position"] += photographed and catalog_kind is not None
    out["position_with_crop"] += row["projected_crops"] > 0
    out["photographed_position_with_crop"] += photographed and row["projected_crops"] > 0
    out["position_with_owner_verified_crop"] += confirmed_crops > 0
    out["photographed_position_with_owner_verified_crop"] += photographed and confirmed_crops > 0
    out["projected_crops_at_position"] += row["projected_crops"]
    out["owner_verified_crops_at_position"] += confirmed_crops
    out["cue/" + row["cue"]] += 1
    out["photographed_cue/" + row["cue"]] += photographed
    out["owner_verified_crop_cue/" + row["cue"]] += confirmed_crops > 0
    out["hard_active"] += excluded is not None
    out["photographed_hard_active"] += photographed and excluded is not None
    out["hard_wrong_shape"] += excluded == state_shape
    out["photographed_hard_wrong_shape"] += photographed and excluded == state_shape
    true_excluded = excluded is not None and catalog_kind == excluded
    out["hard_true_id_excluded"] += true_excluded
    out["photographed_hard_true_id_excluded"] += photographed and true_excluded
    out["hard_true_id_excluded_when_unrestricted_correct"] += true_excluded and baseline_correct
    out["photographed_hard_true_id_excluded_when_unrestricted_correct"] += (
        photographed and true_excluded and baseline_correct)
    for arm, predicted, ties in zip(ARMS, row["predictions"], row["top_ties"], strict=True):
        hit = predicted == name
        out[f"{arm}/exact_id"] += hit
        out[f"{arm}/photographed_exact_id"] += photographed and hit
        out[f"{arm}/top_tie"] += len(ties) > 1
        out[f"{arm}/photographed_top_tie"] += photographed and len(ties) > 1
        out[f"{arm}/true_id_tied_at_top"] += len(ties) > 1 and name in ties
        out[f"{arm}/photographed_true_id_tied_at_top"] += photographed and len(ties) > 1 and name in ties
        if arm == ARMS[0]:
            continue
        gain = hit and not baseline_correct
        loss = baseline_correct and not hit
        out[f"{arm}/id_gain"] += gain
        out[f"{arm}/id_loss"] += loss
        out[f"{arm}/photographed_id_gain"] += photographed and gain
        out[f"{arm}/photographed_id_loss"] += photographed and loss
        out[f"{arm}/gain_from_unrestricted_top_tie"] += gain and name in row["top_ties"][0]


def grade_frame(args, entry, split, result, styles):
    name = entry["id"]
    rgb, owners, visible = frame(args.root, entry, split)
    check(rgb, result["rgb_sha256"])
    output = args.source / f"{name}.json.gz"
    check(output, result["predictions_sha256"])
    with gzip.open(output, "rt", encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream]
    if len(rows) != result["budgets"]["fixed"]:
        raise ValueError(f"Fixed output count changed on {name}")
    build = dict(blocks=[dict(xyz=row["xyz"], block_id=row["predictions"][0]) for row in rows])
    fixed = score(build, visible)
    shift = tuple(fixed["registration"])
    truth = {tuple(block["xyz_world"]): block for block in visible.values()}
    owner_grid = np.asarray(Image.fromarray(owners.astype(np.int32)).resize(
        tuple(result["evidence_size"]), Image.Resampling.NEAREST))
    owners_by_position = defaultdict(set)
    for face, block in visible.items():
        owners_by_position[tuple(block["xyz_world"])].add(face)
    totals = Counter()
    by_geometry = defaultdict(Counter)
    extras = {arm: Counter() for arm in ARMS}
    for expected in truth.values():
        for values in (totals, by_geometry[expected["geometry_kind"]]):
            values["visible"] += 1
            values["visible_atlas_supported"] += expected["block_id"] in styles
    for row in rows:
        x, y = row["evidence_xy"]
        pos = tuple(a + b for a, b in zip(row["xyz"], shift, strict=True))
        expected = truth.get(pos)
        photographed = int(owner_grid[y, x]) in owners_by_position[pos]
        if expected is None:
            for arm, guess in zip(ARMS, row["predictions"], strict=True):
                extras[arm][predicted_geometry(guess, styles)] += 1
            continue
        proven = 0
        for points in row["projected_anchors"]:
            xs, ys = np.asarray(points).T
            photographed_owner = np.isin(owner_grid[ys, xs], list(owners_by_position[pos]))
            proven += bool(photographed_owner.mean() >= .5)
        for values in (totals, by_geometry[expected["geometry_kind"]]):
            grade_match(values, row, expected, styles, photographed, proven)
    if (fixed["correct"], fixed["correct_id"], fixed["extras"]) != (
            totals["exact_position"], totals["unrestricted/exact_id"], extras["unrestricted"].total()):
        raise ValueError(f"Fixed placement or unrestricted ID scoring diverged on {name}")
    return dict(id=name, family=entry["family"], fixed=fixed, source=result["counts"],
                totals=totals, by_truth_geometry=by_geometry, extras_by_predicted_geometry=extras)


def combine(frames):
    totals = Counter()
    source = Counter()
    by_geometry = defaultdict(Counter)
    extras = defaultdict(Counter)
    for row in frames:
        totals.update(row["totals"])
        source.update(row["source"])
        for category, metrics in row["by_truth_geometry"].items():
            by_geometry[category].update(metrics)
        for arm, predicted in row["extras_by_predicted_geometry"].items():
            extras[arm].update(predicted)
    extra_count = extras["unrestricted"].total()
    correct = totals["exact_position"]
    denom = totals["visible"] + correct + extra_count
    totals["missing"] = totals["visible"] - correct
    totals["extras"] = extra_count
    totals["predictions"] = correct + extra_count
    if any(counts.total() != extra_count for counts in extras.values()):
        raise ValueError("An arm changed the fixed extras count")
    f1 = {arm: 2 * totals[f"{arm}/exact_id"] / denom if denom else 1. for arm in ARMS}
    return dict(totals=totals, source=source, by_truth_geometry=by_geometry,
                extras_by_predicted_geometry=extras, position_plus_id_f1=f1)


def grade(args):
    start = perf_counter()
    receipt_path = args.source / "source-receipt.json"
    receipt = read(receipt_path)
    role = receipt["role"]
    entries, split = manifest(role)
    if (receipt["label_access"] or receipt["arms"] != list(ARMS)
            or receipt["fold_sha256"] != MANIFESTS[role][0]
            or (not receipt["complete"] and not args.smoke)):
        raise ValueError("Grade only frozen source predictions with the matching nonsealed manifest")
    check(args.inventory, receipt["inventory_sha256"])
    for path, sha in receipt["parents"].items():
        check(REPO / path, sha)
    _, styles = catalog(args.inventory)
    predictions = receipt["frames"]
    if ([row["id"] for row in predictions] != [row["id"] for row in entries[:len(predictions)]]
            or (receipt["complete"] and len(predictions) != len(entries))):
        raise ValueError("Frozen predictions have different frame membership")
    rows = []
    for entry, prediction in zip(entries[:len(predictions)], predictions, strict=True):
        rows.append(grade_frame(args, entry, split, prediction, styles))
        print(f"{len(rows)}/{len(predictions)} {entry['id']}", flush=True)
    families = {row["family"] for row in rows}
    write(args.out, dict(role=role, complete=receipt["complete"], source_sha256=digest(receipt_path),
          scorer_sha256=digest(Path(__file__)), manifest_sha256=MANIFESTS[role][0], arms=ARMS,
          registration="One coordinate-overlap-maximizing integer translation for all arms per frame",
          ownership="First-hit owner on the baseline winning patch; crop verified at >=50% of unique support patches",
          predicted_extra_geometry="Pinned model envelope and recognized partial block ID family",
          exact_state_properties_scored=False, seconds=perf_counter() - start, summary=combine(rows),
          families={family: combine([row for row in rows if row["family"] == family]) for family in sorted(families)},
          frames=rows))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for arg in ("root", "source", "out"):
        cli.add_argument("--" + arg, type=Path, required=True)
    cli.add_argument("--inventory", type=Path, default=PRIOR / "material-shape-inventory.json")
    cli.add_argument("--smoke", action="store_true")
    args = cli.parse_args()
    if args.out.exists():
        cli.error("Use a fresh grading output")
    grade(args)
