"""Replay the low-contrast material rule on original and already accepted alternate faces."""

import argparse
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image

from material_rank import LOCAL, TEXTURED_THRESHOLD, PatternAtlas
from material_track import check, read, sample_chart_cells, write
from material_vocabulary_audit import indistinguishable_wax_pairs
from evaluation.training_report import trace
from training.dataset import digest, frame


ARMS = ("learned", "original", "grayscale_guard", "extra_faces", "combined")
PAIRS = (
    ("original", "grayscale_guard"), ("original", "extra_faces"), ("original", "combined"),
    ("extra_faces", "combined"), ("grayscale_guard", "combined"),
)
POLICY = "Original whole-tile pattern then chroma with legacy closed RGB fallback. Preserve accepted alternate " \
         "source patches and their original whole/local agreement gate. The guard uses grayscale and edges " \
         "only below the existing luma standard deviation threshold, on whichever crop is being measured."


def matched_ids(full):
    closed = full["matches"]["closed"]
    combo = closed["pattern_then_chroma"]["top"][0]
    flat = full["luma_std"] < TEXTURED_THRESHOLD
    guarded = closed["pattern"]["top"][0] if flat else combo
    return combo, guarded, "flat" if flat else "textured"


def ranked_rows(path, proof):
    check(path, proof)
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        return list(map(json.loads, stream))


def alternate_crops(frozen, row, alternates, atlas):
    points = {tuple(r["alternative_evidence"]) for r in alternates if r.get("alternative_evidence") is not None}
    if not points:
        return {}
    name = row["id"]
    charts = Path(frozen["paths"]["charts"])
    chart = charts / name / "charts.json"
    check(chart, row["chart_sha256"])
    packet = read(chart)
    surface = chart.parent / "source-handoff/surfaces.json"
    check(surface, row["surface_sha256"])
    supports = {plane["id"]: plane["support"] for plane in read(surface)["planes"]}
    fields = charts / f"{name}.npz"
    check(fields, row["fields_sha256"])
    with np.load(fields, allow_pickle=False) as cache:
        normals = cache["normal"]
    rgb_path = Path(frozen["paths"]["root"]) / "frames" / name / "rgb.png"
    check(rgb_path, row["rgb_sha256"])
    with Image.open(rgb_path) as image:
        rgb = np.asarray(image.convert("RGB"), dtype=np.float32) / 255
    points = sorted(points)
    keys, cells = sample_chart_cells(packet, supports, rgb, [dict(evidence_xy=point) for point in points], normals)
    memo = {}
    results = {}
    for point, key in zip(points, keys, strict=True):
        if key is None:
            raise ValueError(f"An accepted alternate no longer has a source chart on {name}/{point}")
        if key not in memo:
            locations, keep, _, _ = cells[key]
            ranks = []
            for mask in (keep, keep & LOCAL):
                x, y = locations[mask].T
                samples = rgb[y, x]
                ranks.append(matched_ids(atlas.ranks(samples, samples, mask, verify=not memo)))
            whole, local = ranks
            if whole[0] != local[0]:
                raise ValueError(f"Frozen alternate failed prior whole/local agreement on {name}/{point}")
            memo[key] = dict(combo=whole[0], guarded=whole[1], contrast=whole[2], chart=key[0], uv=key[1:])
        results[point] = memo[key]
    return results


def source_frame(args, frozen, row, alternate_row, atlas):
    name = row["id"]
    path = args.run / "source" / f"{name}.json.gz"
    main = ranked_rows(path, row["source_rankings_sha256"])
    adds = ranked_rows(args.alternates / f"{name}.json.gz", alternate_row["output_sha256"])
    if alternate_row["parent_sha256"] != row["adjacency_build_sha256"]:
        raise ValueError(f"Original and alternate fixed builds differ for {name}")
    new_crops = alternate_crops(frozen, row, adds, atlas)
    counts = Counter()
    path = args.out / f"{name}.json.gz"
    with gzip.open(path, "wt", encoding="utf-8", compresslevel=3) as stream:
        for original, other in zip(main, adds, strict=True):
            point, evidence = original["xyz"], original["evidence_xy"]
            chart = original.get("chart")
            alternative = other.get("alternative_evidence")
            if (point, evidence, bool(chart)) != (other["xyz"], other["evidence_xy"], other["chart"]):
                raise ValueError(f"Original and alternate candidate provenance differs for {name}/{point}")
            if chart and alternative is not None:
                raise ValueError("The fixed expansion policy only fills absent original charts")
            legacy = original["legacy"]["rgb_closed"][0]
            old, guard, crop = matched_ids(chart["full"]) if chart else (legacy, legacy, "none")
            extra, combined = old, guard
            if alternative is not None:
                rank = new_crops[tuple(alternative)]
                extra, combined = rank["combo"], rank["guarded"]
                crop = rank["contrast"]
            if (old, extra) != (other["rankings"]["fixed_pattern_legacy"], other["rankings"]["source_face_expansion"]):
                raise ValueError(f"Old material policy changed on {name}/{point}")
            branch = "original" if chart else ("alternate" if alternative is not None else "none")
            counts[branch] += 1
            counts[branch + "/" + crop] += 1
            counts[branch + "/guard_changed"] += extra != combined
            payload = dict(xyz=point, evidence_xy=evidence, alternate_evidence=alternative, branch=branch,
                           contrast=crop, ranks=[original["learned"][0], old, guard, extra, combined])
            stream.write(json.dumps(payload, separators=(",", ":")) + "\n")
    if sum(counts[arm] for arm in ("original", "alternate", "none")) != row["outputs"]:
        raise ValueError(f"Fixed output count changed for {name}")
    return dict(id=name, predictions_sha256=digest(path), build_sha256=row["adjacency_build_sha256"], counts=counts)


def source(args):
    start = perf_counter()
    frozen_path = args.run / "source-receipt.json"
    alt_path = args.alternates / "source.json"
    frozen, alternate = read(frozen_path), read(alt_path)
    if not frozen["complete"] or frozen["label_access"] or frozen["smoke_prefix"] is not None or not alternate["complete"]:
        raise ValueError("Need complete material and alternate-face source predictions")
    check(frozen_path, alternate["material_receipt_sha256"])
    panel = Path(frozen["paths"]["panel"])
    check(panel, frozen["panel_sha256"])
    check(panel, alternate["panel_sha256"])
    entries = read(panel)["frames"]
    alt_by_id = {row["id"]: row for row in alternate["frames"]}
    if alt_by_id.keys() != {row["id"] for row in entries} or alt_by_id.keys() != {row["id"] for row in frozen["frames"]}:
        raise ValueError("Combined stages require the same frozen view membership")
    if any(row["split"] not in ("train", "validation") for row in entries):
        raise ValueError("Only nonsealed RGBs are eligible")
    atlas = PatternAtlas(Path(frozen["paths"]["atlas"]), frozen["learned_vocabulary"])
    if atlas.base.receipt != frozen["atlas"] or atlas.assets != frozen["atlas_assets"]:
        raise ValueError("Combined replay atlas differs from original material input")
    args.out.mkdir(parents=True, exist_ok=False)
    rows = []
    for entry in frozen["frames"][:args.prefix]:
        row = source_frame(args, frozen, entry, alt_by_id[entry["id"]], atlas)
        rows.append(row)
        print(f"{len(rows)}/{len(entries)} {row['id']}: {row['counts']['alternate']} accepted alternate crops", flush=True)
    write(args.out / "source-receipt.json", dict(complete=args.prefix is None, label_access=False, arms=ARMS,
          policy=POLICY, threshold=TEXTURED_THRESHOLD, source_material_sha256=digest(frozen_path),
          source_alternate_sha256=digest(alt_path), panel_sha256=frozen["panel_sha256"], atlas=frozen["atlas"],
          code_sha256=digest(Path(__file__)), frames=rows, smoke_prefix=args.prefix,
          counts=sum((row["counts"] for row in rows), Counter()), seconds=perf_counter() - start))


def record(bucket, expected, names, aliases):
    raw = {arm: name == expected for arm, name in zip(ARMS, names, strict=True)}
    visual_truth = aliases.get(expected, expected)
    visual = {arm: aliases.get(name, name) == visual_truth for arm, name in zip(ARMS, names, strict=True)}
    bucket["sample"] += 1
    for tag, hits in (("exact", raw), ("visual", visual)):
        for arm, hit in hits.items():
            bucket[arm + "/" + tag] += hit
        for before, after in PAIRS:
            key = f"{after}_vs_{before}/{tag}"
            bucket[key + "/gain"] += hits[after] and not hits[before]
            bucket[key + "/loss"] += hits[before] and not hits[after]
    return raw


def score_frame(args, frozen, entry, source_row, reference, aliases):
    name = entry["id"]
    path = Path(frozen["paths"]["builds"]) / f"{name}.json"
    check(path, source_row["build_sha256"])
    build = read(path)
    branch = frozen["selector_arm"]
    ref = reference.get("selectors", reference)[branch]
    if "build_sha256" in ref and ref["build_sha256"] != source_row["build_sha256"]:
        raise ValueError(f"Fixed registration belongs to another build for {name}")
    _, owners, visible = frame(Path(frozen["paths"]["root"]), entry, entry["split"])
    truth = {tuple(block["xyz_world"]): block["block_id"] for block in visible.values()}
    registered = trace(build, owners, visible, ref["registration"])
    owner_grid = np.asarray(Image.fromarray(owners.astype(np.int32)).resize(tuple(build["evidence_size"]), Image.Resampling.NEAREST))
    preds = ranked_rows(args.out / f"{name}.json.gz", source_row["predictions_sha256"])
    groups = defaultdict(Counter)
    regressions = defaultdict(Counter)
    for (point, (owned, old_learned)), block, prediction in zip(registered.items(), build["blocks"], preds, strict=True):
        if (prediction["xyz"], prediction["evidence_xy"], prediction["ranks"][0]) != (block["xyz"], block["evidence_xy"], old_learned):
            raise ValueError(f"Prediction order or original evidence changed for {name}")
        expected = truth.get(point)
        if expected is None:
            continue
        path_kind, contrast = prediction["branch"], prediction["contrast"]
        scopes = ["coordinate", "coordinate/" + path_kind]
        if owned:
            scopes.extend(("photographed", "photographed/" + path_kind, "photographed/" + path_kind + "/" + contrast))
        alternate = prediction.get("alternate_evidence")
        if alternate is not None:
            x, y = alternate
            alternate_hit = visible.get(int(owner_grid[y, x]))
            if alternate_hit and tuple(alternate_hit["xyz_world"]) == point:
                scopes.extend(("alternate_patch_photographed", "alternate_patch_photographed/" + contrast))
        for scope in scopes:
            record(groups[scope], expected, prediction["ranks"], aliases)
        if owned and prediction["ranks"][-2] != prediction["ranks"][-1]:
            raw = [guess == expected for guess in prediction["ranks"][-2:]]
            if raw[0] != raw[1]:
                regressions["gains" if raw[1] else "losses"][expected] += 1
    fixed = dict(visible=len(truth), outputs=len(build["blocks"]), correct=groups["coordinate"]["sample"],
                 correct_id=groups["coordinate"]["learned/exact"], own=groups["photographed"]["sample"],
                 own_id=groups["photographed"]["learned/exact"])
    fixed.update(missing=fixed["visible"] - fixed["correct"], extras=fixed["outputs"] - fixed["correct"])
    if any(ref[key] != fixed[key] for key in ("correct", "correct_id", "own", "own_id", "missing", "extras")):
        raise ValueError(f"Original fixed geometry and learned ID score failed to replay for {name}")
    return dict(id=name, family=entry["family"], fit_overlap=reference.get("fit_family_overlap", False),
                placement=fixed, groups=groups, correct_label_changes_from_guard_after_faces=regressions)


def grade(args):
    start = perf_counter()
    receipt_path = args.out / "source-receipt.json"
    receipt = read(receipt_path)
    if not receipt["complete"] or receipt["label_access"] or receipt["arms"] != list(ARMS):
        raise ValueError("Freeze complete source predictions before scoring")
    check(args.run / "source-receipt.json", receipt["source_material_sha256"])
    frozen = read(args.run / "source-receipt.json")
    panel_path = Path(frozen["paths"]["panel"])
    check(panel_path, receipt["panel_sha256"])
    meta = Path(frozen["paths"]["atlas"]) / "atlas.json"
    check(meta, frozen["atlas"]["metadata_sha256"])
    aliases = indistinguishable_wax_pairs(read(meta))
    panel = read(panel_path)["frames"]
    refs = {row["id"]: row for row in read(args.reference)["frames"]}
    source_rows = {row["id"]: row for row in receipt["frames"]}
    if refs.keys() != {row["id"] for row in panel} or refs.keys() != source_rows.keys():
        raise ValueError("Source, panel, and registrations must cover exactly the same views")
    rows = [score_frame(args, frozen, entry, source_rows[entry["id"]], refs[entry["id"]], aliases) for entry in panel]
    result = {}
    for label, pool in (("all", rows), ("fit_disjoint", [row for row in rows if not row["fit_overlap"]])):
        placement = sum((Counter(row["placement"]) for row in pool), Counter())
        groups = defaultdict(Counter)
        for row in pool:
            for scope, values in row["groups"].items():
                groups[scope].update(values)
        denominator = placement["visible"] + placement["outputs"]
        typed = {arm: 2 * groups["coordinate"][arm + "/exact"] / denominator for arm in ARMS} if denominator else {}
        result[label] = dict(frames=len(pool), placement=placement, typed_f1=typed, groups=groups)
    write(args.out / "scores.json", dict(source_sha256=digest(receipt_path), reference_sha256=digest(args.reference),
          code_sha256=digest(Path(__file__)), wax_aliases=aliases, summaries=result, frames=rows,
          seconds=perf_counter() - start))
    print(json.dumps(result["all"]["groups"]["photographed"], indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("source", "grade"))
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--alternates", type=Path)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--prefix", type=int)
    args = parser.parse_args()
    if args.action == "source" and args.alternates is None:
        parser.error("source requires --alternates")
    if args.action == "grade" and (args.reference is None or args.prefix is not None):
        parser.error("grade requires --reference and the full source panel")
    (source if args.action == "source" else grade)(args)


if __name__ == "__main__":
    main()
