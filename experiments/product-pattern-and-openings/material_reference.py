"""Reference-only rectification diagnostic on already positioned, photographed winners."""

import argparse
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image

from material_grade import LEARNED, exact_sample_fraction, record_counts
from material_rank import FULL, LOCAL, PatternAtlas, TEXTURED_THRESHOLD
from material_track import MIN_GRID_COVERAGE, OUT, check, read, write

from evaluation.material_atlas_probe import quad_samples
from training.dataset import digest, frame


MATCHERS = ("rgb_common", "pattern", "chroma", "pattern_then_chroma")


def corner_error(source, truth):
    """Best cyclic or reversed normalized RMS corner error, in true face-size units."""
    candidates = [np.roll(vertices, k, axis=0) for vertices in (truth, truth[::-1]) for k in range(4)]
    size = np.linalg.norm(np.roll(truth, -1, axis=0) - truth, axis=1).mean()
    return min(float(np.sqrt(((row - source)**2).sum(axis=1).mean())) for row in candidates) / max(size, 1e-8)


def classify(names, original, chart, exact, expected, ownership, label, counters):
    source_chart = original.get("chart")
    for context in ("full", "local"):
        if context not in exact:
            continue
        reading = exact[context]
        records = {LEARNED: original["learned"], "legacy_rgb_closed": original["legacy"]["rgb_closed"]}
        for name in MATCHERS:
            records["oracle_" + name] = reading["matches"]["closed"][name]["top"]
        groups = ["all_exact_crops", "exact_crop_textured" if reading["luma_std"] >= TEXTURED_THRESHOLD else "exact_crop_flat"]
        if source_chart:
            for name in MATCHERS:
                records["source_" + name] = source_chart[context]["matches"]["closed"][name]["top"]
            groups.append("same_winners_with_source_chart")
            if ownership[context] >= .8:
                groups.append("same_winners_with_80pct_own_samples")
                error = corner_error(chart, expected)
                groups.append("same_winners_corner_rms/" + ("below_0.15" if error < .15 else "above_0.15"))
        else:
            groups.append("same_winners_without_source_chart")
        for name in names:
            for group in groups:
                record_counts(counters[name + "/" + context + "/" + group], label, records, LEARNED)


def frame_diagnostic(args, source, scored, entry, frozen, atlas):
    name = entry["id"]
    rgb_path, owners, visible = frame(Path(source["paths"]["root"]), entry, entry["split"])
    labels = read(rgb_path.parent / "labels.json")
    faces = {label["id"]: label for label in labels["faces"]}
    path = args.run / "source" / f"{name}.json.gz"
    check(path, frozen["source_rankings_sha256"])
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        records = [json.loads(line) for line in stream]
    path = args.run / "source" / f"{name}.npz"
    check(path, frozen["sample_coordinates_sha256"])
    with np.load(path, allow_pickle=False) as data:
        quads, sample_xy = data["quad"], data["xy"]
    build_path = Path(source["paths"]["builds"]) / (name + ".json")
    check(build_path, frozen["adjacency_build_sha256"])
    build = read(build_path)
    with Image.open(rgb_path) as image:
        rgb = np.asarray(image.convert("RGB"), dtype=np.float32) / 255
    sampled = np.asarray(Image.fromarray(owners.astype(np.int32)).resize(
        tuple(build["evidence_size"]), Image.Resampling.NEAREST))
    faces_by_point = defaultdict(list)
    for face_id, block in visible.items():
        faces_by_point[tuple(block["xyz_world"])].append(face_id)
    counters = defaultdict(Counter)
    names = ("all", "fit_seen" if scored["fit_family_overlap"] else "fit_disjoint")
    counts = Counter()
    for record, quad, xy in zip(records, quads, sample_xy, strict=True):
        x, y = record["evidence_xy"]
        face = int(sampled[y, x])
        hit = visible.get(face)
        xyz = tuple(a + b for a, b in zip(record["xyz"], scored["registration"], strict=True))
        if hit is None or tuple(hit["xyz_world"]) != xyz:
            continue
        counts["owned_exact_winner"] += 1
        if "chart" in record:
            counts["owned_exact_winner_chart"] += 1
        corners = np.asarray(faces[face]["corners_px"], dtype=np.float64)
        pixels, keep = quad_samples(rgb, owners, face, corners)
        exact = {}
        for context, source_mask in (("full", FULL), ("local", LOCAL)):
            cut = keep & source_mask
            if cut.sum() < MIN_GRID_COVERAGE * source_mask.sum():
                counts[context + "_insufficient_owner_pixels"] += 1
                continue
            grid = pixels[source_mask[keep]]
            exact[context] = atlas.ranks(grid, grid, cut)
        fractions = {"full": exact_sample_fraction(xy, owners, faces_by_point[xyz]),
                     "local": exact_sample_fraction(xy[LOCAL], owners, faces_by_point[xyz])}
        classify(names, record, quad, exact, corners, fractions, hit["block_id"], counters)
    if counts["owned_exact_winner"] != scored["placement"]["own"]:
        raise ValueError(f"Reference diagnostic must use the exact scored winner set: {name}")
    print(f"{name}: {counts['owned_exact_winner']} owned winners, {counters['all/full/all_exact_crops']['sample']} exact rectifications", flush=True)
    return dict(id=name, counts=counts, cohorts=counters)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=OUT)
    args = parser.parse_args()
    start = perf_counter()
    source_path = args.run / "source-receipt.json"
    source = read(source_path)
    scores_path = args.run / "scores.json"
    scores = read(scores_path)
    check(source_path, scores["source_receipt_sha256"])
    if source["label_access"] or not source["complete"] or source["smoke_prefix"] is not None:
        raise ValueError("Reference diagnosis requires complete preceding source ranking and scoring receipts")
    atlas = PatternAtlas(Path(source["paths"]["atlas"]), source["learned_vocabulary"])
    if source["atlas"] != atlas.base.receipt or source["atlas_assets"] != atlas.assets:
        raise ValueError("Reference and source crop atlas provenance differs")
    frames_by_id = {row["id"]: row for row in scores["frames"]}
    source_by_id = {row["id"]: row for row in source["frames"]}
    panel = Path(source["paths"]["panel"])
    check(panel, source["panel_sha256"])
    result = {"frames": [], "counts": Counter(), "cohorts": defaultdict(Counter)}
    for entry in read(panel)["frames"]:
        name = entry["id"]
        row = frame_diagnostic(args, source, frames_by_id[name], entry, source_by_id[name], atlas)
        result["frames"].append(row)
        result["counts"].update(row["counts"])
        for group, values in row["cohorts"].items():
            result["cohorts"][group].update(values)
    report = dict(**result, seconds=perf_counter() - start, label_access=True,
                  scorer_code_sha256=digest(Path(__file__)), source_receipt_sha256=digest(source_path),
                  source_scores_sha256=digest(scores_path),
                  intervention="Replace source chart geometry and masks with the recorded corners and native first-hit ownership for the exact RGB winner's face."
                               " Require at least 75% owned samples in each diagnostic crop. Positions are fixed.")
    write(args.run / "exact-crop-reference-diagnostic.json", report)


if __name__ == "__main__":
    main()
