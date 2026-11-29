"""Replace material at frozen geometry winners using a fixed screenshot crop."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image
import torch

from evaluation.material_atlas_probe import GRID, VALIDATION_SHA256, load_atlas
from evaluation.material_swap import GEOMETRIES, HEADS, fingerprint, typed_matches
from evaluation.training_report import summarize, trace
from training.dataset import digest, frame
from unrenderer.predict import predict


CROP_SIZE = 16
NATIVE_PATCH_SIZE = 4
CROP_MASK = np.ones(GRID * GRID, dtype=bool)


def crop_materials(image, atlas, evidence_xy):
    center_x, center_y = (NATIVE_PATCH_SIZE * coordinate + NATIVE_PATCH_SIZE // 2 for coordinate in evidence_xy)
    radius = CROP_SIZE // 2
    bounds = (max(0, center_x - radius), max(0, center_y - radius),
              min(image.width, center_x + radius), min(image.height, center_y + radius))
    crop = image.crop(bounds)
    pixels = np.asarray(crop, dtype=np.float32).reshape(-1, 3) / 255
    sample = crop.resize((GRID, GRID), Image.Resampling.BOX)
    grid = np.asarray(sample, dtype=np.float32).reshape(-1, 3) / 255
    rankings, _ = atlas.rank(pixels, grid, CROP_MASK)
    return {name: ranked[0] for name, ranked in rankings.items()}


def predict_materials(rgb, atlas, builds):
    patches = dict.fromkeys(tuple(block["evidence_xy"]) for build in builds.values() for block in build["blocks"])
    with Image.open(rgb) as source:
        image = source.convert("RGB")
        return {patch: crop_materials(image, atlas, patch) for patch in patches}


def measure(entry, build, cached, owners, visible, frozen, control, arms):
    registration = tuple(frozen["registration"])
    traced = trace(build, owners, visible, registration)
    points = list(traced)
    own = {point for point, (owned, _) in traced.items() if owned}
    patches = [tuple(block["evidence_xy"]) for block in build["blocks"]]
    if fingerprint(sorted((point, *patch) for point, patch in zip(points, patches, strict=True))) != (
            frozen["positions_and_winning_patches_sha256"]):
        raise ValueError(f"Frozen positions or winning patches changed on {entry['id']}")
    truth = {tuple(block["xyz_world"]): block["block_id"] for block in visible.values()}
    original_ids = [material for _, material in traced.values()]
    original = typed_matches(original_ids, points, truth)
    hits = len(truth.keys() & traced.keys())
    check = dict(correct=hits, missing=len(truth) - hits, extras=len(points) - hits, own=len(own),
                 correct_id=len(original), own_id=len(original & own))
    if any(control[key] != value for key, value in check.items()):
        raise ValueError(f"Original control did not replay on {entry['id']}")
    rows = {}
    for arm in arms:
        ids = [cached[patch][arm] for patch in patches]
        matches = typed_matches(ids, points, truth)
        owned = matches & own
        rows[arm] = dict(id=entry["id"], family=entry["family"], registration=registration,
                         **{**check, "correct_id": len(matches), "own_id": len(owned)},
                         correct_id_gained=len(matches - original), correct_id_lost=len(original - matches),
                         own_id_gained=len((matches - original) & own), own_id_lost=len((original - matches) & own),
                         changed_materials=sum(new != old for new, old in zip(ids, original_ids, strict=True)))
    return rows


def report(rows, families):
    return dict(**summarize(rows), frames=rows,
                families={family: summarize([row for row in rows if row["family"] == family]) for family in families})


def checkpoint_paths(directory, receipt):
    paths = {head: directory / f"{head}.pt" for head in HEADS}
    vocabularies = []
    for head, path in paths.items():
        if digest(path) != receipt["checkpoint_sha256"][head]:
            raise ValueError(f"Checkpoint differs from frozen material swap: {path}")
        stored = torch.load(path, weights_only=True, map_location="cpu")
        vocabularies.append(frozenset(stored["materials"]))
    if len(set(vocabularies)) != 1:
        raise ValueError("Frozen heads need a common vocabulary for the closed atlas arm")
    return paths, vocabularies[0]


def analyze(root, snapshot, checkpoints, swaps, atlas_directory):
    start = perf_counter()
    torch.set_num_threads(1)
    if digest(snapshot) != VALIDATION_SHA256:
        raise ValueError("This probe requires the frozen 16-frame pilot-01 validation manifest")
    entries = json.loads(snapshot.read_text(encoding="utf-8"))["frames"]
    receipt = json.loads(swaps.read_text(encoding="utf-8"))
    if (receipt["snapshot"], receipt["split"], receipt["decoder"], receipt["frames"]) != (
            VALIDATION_SHA256, "validation", "independent", entries):
        raise ValueError("Material swap receipt disagrees with the frozen split and decoder")
    paths, vocabulary = checkpoint_paths(checkpoints, receipt)
    atlas = load_atlas(atlas_directory, vocabulary)
    evidence = receipt["geometry"]
    families = receipt["families"]
    frozen = {g: {row["id"]: row for row in evidence[g]["frozen_geometry"]} for g in GEOMETRIES}
    controls = {g: {row["id"]: row for row in evidence[g]["material_arms"][g]["frames"]} for g in GEOMETRIES}
    results = {g: {arm: [] for arm in atlas.catalogs} for g in GEOMETRIES}
    crop_receipts = []
    for entry in entries:
        name = entry["id"]
        rgb = root / "frames" / name / "rgb.png"
        builds = {g: predict(rgb, paths[g], decoder="independent") for g in GEOMETRIES}
        for geometry, build in builds.items():
            if fingerprint(build) != frozen[geometry][name]["baseline_build_sha256"]:
                raise ValueError(f"Frozen {geometry} build did not replay on {name}")
        crop_start = perf_counter()
        cached = predict_materials(rgb, atlas, builds)
        crop_receipts.append(dict(id=name, unique_crops=len(cached), atlas_seconds=perf_counter() - crop_start))

        # Reference ownership and true materials enter only after predictions are fixed.
        _, owners, visible = frame(root, entry, "validation")
        for geometry, build in builds.items():
            measured = measure(entry, build, cached, owners, visible, frozen[geometry][name],
                               controls[geometry][name], atlas.catalogs)
            for arm, row in measured.items():
                results[geometry][arm].append(row)

    comparison = {}
    for geometry, arms in results.items():
        learned = evidence[geometry]["material_arms"]
        # Select a single prior learned checkpoint per geometry for descriptive comparison only.
        best = max(HEADS, key=lambda head: (learned[head]["own_id"], learned[head]["correct_id"]))
        comparison[geometry] = dict(incumbent=learned[geometry], best_learned_head=best,
                                    best_learned=learned[best],
                                    atlas={arm: report(rows, families) for arm, rows in arms.items()})
    return dict(
        scope="Screenshot RGB only for atlas classification, at frozen geometry winners",
        crop=dict(native_pixels=CROP_SIZE, atlas_grid=GRID, patch_pixels=NATIVE_PATCH_SIZE,
                  edge_rule="Clip to screenshot bounds before BOX resizing"),
        baseline_rule="Best prior learned checkpoint by overall own-ID count then typed-coordinate count",
        snapshot_sha256=VALIDATION_SHA256, swaps_sha256=digest(swaps),
        checkpoint_sha256=receipt["checkpoint_sha256"], atlas=atlas.receipt,
        code_sha256={"swap": digest(Path(__file__)), "matcher": digest(Path(load_atlas.__code__.co_filename))},
        candidate_catalog_sizes={arm: len(ids) for arm, ids in atlas.support.items()},
        elapsed_seconds=perf_counter() - start, crop_receipts=crop_receipts, geometry=comparison,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "snapshot", "checkpoints", "swaps", "atlas", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Use a fresh report path")
    result = analyze(args.root, args.snapshot, args.checkpoints, args.swaps, args.atlas)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
