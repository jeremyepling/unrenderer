"""Freeze paired angled views and build pinned camera/texture source caches."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from time import perf_counter

import numpy as np

from evaluation import native_scale_panel as native
from evaluation.native_scale_panel import check, digest, read, write_receipt


WORKSPACE = Path(__file__).resolve().parents[4]
ROOT = Path("D:/MinecraftDatasets/visible-block-training-v1")
LEGACY = WORKSPACE / "minecraft-image-reconstruction"
ASSETS = WORKSPACE / "workspace/artifacts/reconstruction-fixtures"
RUNTIME = ASSETS / "runtime"
ATLAS = ASSETS / "floating-front-100-v1-java26.3/atlas"
PARENT = WORKSPACE / "unrenderer/runs/product-camera-texture-36"
FIT = WORKSPACE / "unrenderer-worktrees/camera-relative/datasets/camera-relative/train.json"
PARENT_HASH = "b4215818351ba4409f8f440ef33215f5a040a6156d3f43a022108f125a45f82e"
FIT_HASH = "e9a61164ddc1024ca535bfb65849b75fe7f6fe95353e6db813e5dfd693986c75"


def freeze(root, condition, trigger_file=None):
    plan = root / "plan.json"
    check(plan, native.PLAN_SHA256)
    check(PARENT / "panel.json", PARENT_HASH)
    check(FIT, FIT_HASH)
    parents = read(PARENT / "panel.json")["frames"]
    fitted = {e["family"] for e in read(FIT)["frames"]}
    lookup = {e["id"]: e for b in read(plan)["batches"] for e in b if e["split"] in native.NONSEALED}
    if trigger_file is not None:
        by_id = {row["id"]: row for row in parents}
        selected = read(trigger_file)
        if len(selected) != 4 or len(set(selected)) != 4:
            raise ValueError("Expected four distinct previously triggered frontal IDs")
        rows = [capture_entry(root, lookup, by_id[parent_id],
                              parent_id.replace("-near-frontal-noon", f"-{angle}-noon"))
                for parent_id in selected for angle in ("left", "right")]
        if any(row is None for row in rows):
            raise ValueError("A triggered layout is missing an eligible paired angle")
        return dict(dataset=native.DATASET, plan_sha256=native.PLAN_SHA256, fit_snapshot_sha256=FIT_HASH,
                    parent_snapshot_sha256=PARENT_HASH, trigger_manifest_sha256=digest(trigger_file),
                    policy="Both angled noon views for each layout selected by the frontal source gate.",
                    frames=rows)
    available = {}
    for e in parents:
        if e["family"] not in fitted:
            available.setdefault(e["family"], []).append(e)
    rows = []
    for i, family in enumerate(sorted(available)):
        angle = ("left", "right")[i % 2]
        ordered = sorted(available[family], key=lambda e: sha256(e["id"].encode()).hexdigest())
        selected = None
        for parent in ordered:
            if condition == "angle":
                name = parent["id"].replace("-near-frontal-noon", f"-{angle}-noon")
            else:
                prefix = parent["id"].removesuffix("-noon")
                name = next((prefix + "-" + light for light in ("afternoon", "morning")
                             if prefix + "-" + light in lookup), None)
                if name is None:
                    continue
            selected = capture_entry(root, lookup, parent, name)
            if selected is not None:
                break
        if selected is None:
            raise ValueError(f"No eligible paired view found for {family}")
        rows.append(selected)
    if len(rows) != 8:
        raise ValueError("Expected eight model-fit-disjoint family pairs")
    return dict(dataset=native.DATASET, plan_sha256=native.PLAN_SHA256, fit_snapshot_sha256=FIT_HASH,
                parent_snapshot_sha256=PARENT_HASH, policy=("One same layout/variant/palette/noon angle counterpart "
                "per fit-disjoint product family, parent chosen by ID hash; alternate left/right in family order."
                if condition == "angle" else "Same layout, variant, palette and near-frontal angle. Use afternoon "
                "when available, otherwise morning. One paired view per fit-disjoint family."),
                frames=rows)


def capture_entry(root, lookup, parent, name):
    entry = lookup[name]
    if any(entry[key] != parent[key] for key in ("layout", "palette", "family", "member")):
        raise ValueError(f"Unexpected matched capture for {name}")
    frame_path = root / "frames" / name / "frame.json"
    header = read(frame_path)
    if not header["framing"]["accepted"] or header["counts"]["visible_decorative_blocks"]:
        return None
    check(frame_path.parent / "rgb.png", header["files"]["rgb.png"])
    return dict(entry, paired_frontal_id=parent["id"], frame_sha256=digest(frame_path),
                files=header["files"], visible_blocks=header["counts"]["visible_blocks"])


def fresh_ruler_panel(root, exclude=(), seed="ruler-fresh-2026-11-30"):
    plan_path = root / "plan.json"
    check(plan_path, native.PLAN_SHA256)
    check(FIT, FIT_HASH)
    check(PARENT / "panel.json", PARENT_HASH)
    experiment = Path(__file__).resolve().parent
    old = [PARENT / "panel.json", experiment.parent / "specialist-evidence/native-scale-panel.json"]
    old.extend((experiment.parents[1] / "datasets/camera-relative").glob("*.json"))
    old.extend(exclude)
    used_layouts = set()
    for path in old:
        for entry in read(path).get("frames", []):
            used_layouts.add(entry.get("layout", entry["id"].rsplit("-v", 1)[0]))
    fit_families = {e["family"] for e in read(FIT)["frames"]}
    candidates = {}
    for batch in read(plan_path)["batches"]:
        for entry in batch:
            if (entry["split"] not in native.NONSEALED or entry["family"] in fit_families
                    or entry["layout"] in used_layouts or entry["lighting"] != "noon"
                    or entry["angle"] != "near-frontal"):
                continue
            candidates.setdefault(entry["family"], []).append(entry)
    rows = []
    for family, frames in sorted(candidates.items()):
        def order(entry):
            return sha256((seed + ":" + entry["id"]).encode()).hexdigest()
        for entry in sorted(frames, key=order):
            row = capture_entry(root, {entry["id"]: entry}, entry, entry["id"])
            if row is not None:
                row.pop("paired_frontal_id")
                rows.append(row)
                break
        else:
            raise ValueError(f"No eligible fresh full-cube capture for {family}")
    if len(rows) != 16:
        raise ValueError("Expected 16 distinct families excluded from checkpoint fitting")
    panel = dict(dataset=native.DATASET, plan_sha256=native.PLAN_SHA256, fit_snapshot_sha256=FIT_HASH,
                 parent_snapshot_sha256=PARENT_HASH,
                 exclusions={str(path.name): digest(path) for path in old},
                 policy="One hashed near-frontal noon view per fit-disjoint family. Exclude all layouts in "
                 "the product, native-scale and camera-relative benchmark manifests. Only accepted full-cube frames.",
                 frames=rows)
    if exclude:
        panel["additional_exclusions"] = {path.parent.name + "/" + path.name: digest(path) for path in exclude}
        panel["exclusions"] = {str(path.name): digest(path) for path in old if path not in exclude}
        panel["selection_seed"] = seed
        panel["policy"] += " Exclude the additional manifest layouts as well."
    return panel


def init_builder():
    global build_archived
    for path in (RUNTIME / "onnxruntime-1.23.2", RUNTIME / "opencv-4.12.0.88", LEGACY):
        sys.path.insert(0, str(path))
    import training
    training.__path__.append(str(LEGACY / "training"))
    from engine import surface_fields
    from engine.floating import build

    check(Path(build.__code__.co_filename), native.ARCHIVED_BUILDER_SHA256)
    os.environ["MCIR_PREPARED_ATLAS_26_3"] = str(ATLAS)
    for kind, (file, sha) in native.MODELS.items():
        env, expected_file, expected_sha = surface_fields.MODELS[kind]
        if (file, sha) != (expected_file, expected_sha):
            raise ValueError("Unexpected archived source model")
        os.environ[env] = str(RUNTIME / "surface-models" / file)
    surface_fields.SETTINGS["threads"] = 2
    build_archived = build


def cache_frame(root, cache, row):
    name = row["id"]
    folder = root / "frames" / name
    rgb = folder / "rgb.png"
    check(folder / "frame.json", row["frame_sha256"])
    check(rgb, row["files"]["rgb.png"])
    out = cache / name
    build_archived(rgb, out)
    chart = out / "charts.json"
    packet = read(chart)
    native.chart_convention(packet, row["files"]["rgb.png"])
    sample_path = cache / f"{name}.npz"
    np.savez_compressed(sample_path, **native.sampled_maps(out, row["files"]["rgb.png"]))
    return dict(id=name, rgb_sha256=row["files"]["rgb.png"], charts_sha256=digest(chart),
                field_sha256=digest(sample_path), chart_count=len(packet["charts"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--condition", choices=("angle", "lighting"), default="angle")
    parser.add_argument("--trigger-file", type=Path, help="Freeze both angles of four previously triggered frontal IDs")
    parser.add_argument("--fresh-ruler-panel", action="store_true", help="Use 16 fresh model-fit-disjoint layouts")
    parser.add_argument("--exclude-layouts", type=Path, action="append", default=[])
    parser.add_argument("--selection-seed", default="ruler-fresh-2026-11-30")
    args = parser.parse_args()
    sys.dont_write_bytecode = True
    start = perf_counter()
    if args.exclude_layouts and not args.fresh_ruler_panel:
        parser.error("--exclude-layouts requires --fresh-ruler-panel")
    panel = (fresh_ruler_panel(args.root, args.exclude_layouts, args.selection_seed) if args.fresh_ruler_panel
             else freeze(args.root, args.condition, args.trigger_file))
    args.out.mkdir(parents=True, exist_ok=True)
    snapshot = args.out / "panel.json"
    if snapshot.exists() and read(snapshot) != panel:
        raise ValueError("The transfer freeze changed")
    write_receipt(snapshot, panel)
    revision = subprocess.check_output(["git", "-C", str(LEGACY), "rev-parse", "HEAD"], text=True).strip()
    if revision != native.LEGACY_REVISION:
        raise ValueError("Unexpected archive revision")
    check(ATLAS / "atlas.json", native.ATLAS_SHA256)
    atlas_meta = read(ATLAS / "atlas.json")
    check(ATLAS / "atlas.png", atlas_meta["atlas_sha256"])
    for file, sha in native.MODELS.values():
        check(RUNTIME / "surface-models" / file, sha)
    cache = args.out / "charts"
    cache.mkdir(exist_ok=False)
    with ProcessPoolExecutor(max_workers=args.workers, initializer=init_builder) as pool:
        jobs = [pool.submit(cache_frame, args.root, cache, row) for row in panel["frames"]]
        frames = [job.result() for job in jobs]
    write_receipt(cache / "receipt.json", dict(
        complete=True, snapshot_sha256=digest(snapshot), frames=frames, device="CPU", workers=args.workers,
        archive_revision=revision, archived_builder_sha256=native.ARCHIVED_BUILDER_SHA256,
        atlas_sha256=native.ATLAS_SHA256, model_sha256={name: val[1] for name, val in native.MODELS.items()},
        elapsed_seconds=perf_counter()-start,
    ))
    print(f"Frozen {len(frames)} matched-angle caches in {perf_counter()-start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
