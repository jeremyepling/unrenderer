"""Freeze V2 screenshot inputs and cache archived RGB-only charts, depth and normals."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path
import subprocess
import sys
from time import perf_counter


WORKSPACE = Path(__file__).resolve().parents[4]
PRODUCT = WORKSPACE / "unrenderer-worktrees/product-pattern-and-openings"
sys.path[:0] = [str(PRODUCT), str(PRODUCT / "experiments/product-pattern-and-openings")]

from transfer_cache import ATLAS, LEGACY, RUNTIME, cache_frame, init_builder, native
from evaluation.native_scale_panel import check, digest, read, write_receipt


def freeze(root, manifest):
    frames = read(manifest)["frames"]
    if len(frames) != 108 or len({row["id"] for row in frames}) != 108:
        raise ValueError("Expected the complete 108-image V2 validation manifest")
    rows = []
    for row in frames:
        name = row["id"]
        if Path(name).name != name or name in (".", ".."):
            raise ValueError(f"Invalid frame ID {name}")
        source = root / "frames" / name / "frame.json"
        check(source, row["frame_sha256"])
        record = read(source)
        if (record["id"], record["split"], record["family"]) != (name, "validation", row["family"]):
            raise ValueError(f"Unexpected frame receipt identity: {name}")
        # Only metadata needed to authenticate an RGB or identify scoring cohorts crosses this boundary.
        rows.append(dict(row, split="validation", scene_id=record["scene_id"], tier=record["tier"],
                         angle=record["angle"], lighting=record["lighting"],
                         files={"rgb.png": record["files"]["rgb.png"]}))
    if Counter(row["tier"] for row in rows) != {0: 36, 1: 36, 2: 36}:
        raise ValueError("Expected 36 images per tier")
    return rows


def smoke_rows(frames):
    groups = defaultdict(list)
    for row in frames:
        groups[row["scene_id"], row["angle"], row["lighting"]].append(row)
    if any({row["tier"] for row in group} != {0, 1, 2} for group in groups.values()):
        raise ValueError("Incomplete matched group")
    chosen = min(groups.values(), key=lambda group: tuple(sorted(row["files"]["rgb.png"] for row in group)))
    return sorted(chosen, key=lambda row: row["tier"])


def cached_row(cache, row):
    name = row["id"]
    path = cache / "verified" / f"{name}.json"
    if not path.exists():
        return None
    record = read(path)
    if (record["id"], record["rgb_sha256"]) != (name, row["files"]["rgb.png"]):
        raise ValueError(f"Cached RGB changed for {name}")
    check(cache / name / "charts.json", record["charts_sha256"])
    check(cache / f"{name}.npz", record["field_sha256"])
    packet = read(cache / name / "charts.json")
    check(cache / name / "source-handoff/surfaces.json", packet["surfaces_sha256"])
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("root", "manifest", "out"):
        parser.add_argument(f"--{option}", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--smoke", action="store_true", help="Run only one fixed exposure across all three tiers")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("Use a positive worker count")
    start = perf_counter()
    rows = freeze(args.root, args.manifest)
    args.out.mkdir(parents=True, exist_ok=True)
    panel = args.out / "panel.json"
    frozen = dict(dataset="realistic-training-pilot-v2", manifest_sha256=digest(args.manifest), frames=rows)
    if panel.exists() and read(panel) != frozen:
        raise ValueError("The existing RGB panel does not match the frozen validation manifest")
    if not panel.exists():
        write_receipt(panel, frozen)
    revision = subprocess.check_output(["git", "-C", str(LEGACY), "rev-parse", "HEAD"], text=True).strip()
    if revision != native.LEGACY_REVISION:
        raise ValueError("Unexpected archived chart repository revision")
    check(ATLAS / "atlas.json", native.ATLAS_SHA256)
    check(ATLAS / "atlas.png", read(ATLAS / "atlas.json")["atlas_sha256"])
    for file, digest_value in native.MODELS.values():
        check(RUNTIME / "surface-models" / file, digest_value)
    cache = args.out / "charts"
    verified = cache / "verified"
    verified.mkdir(parents=True, exist_ok=True)
    selected = smoke_rows(rows) if args.smoke else rows
    records = {}
    for row in selected:
        if record := cached_row(cache, row):
            check(args.root / "frames" / row["id"] / "rgb.png", record["rgb_sha256"])
            records[row["id"]] = record
    pending = [row for row in selected if row["id"] not in records]
    with ProcessPoolExecutor(max_workers=args.workers, initializer=init_builder) as pool:
        jobs = {pool.submit(cache_frame, args.root, cache, row): row["id"] for row in pending}
        for job in as_completed(jobs):
            name = jobs[job]
            record = job.result()
            write_receipt(verified / f"{name}.json", record)
            records[name] = record
            print(f"{len(records)}/{len(selected)} {name}: {record['chart_count']} charts", flush=True)
    write_receipt(cache / ("smoke-receipt.json" if args.smoke else "receipt.json"), dict(
        complete=not args.smoke, snapshot_sha256=digest(panel), label_access=False,
        frames=[records[row["id"]] for row in selected],
        device="CPU", workers=args.workers, source_code_sha256=digest(Path(__file__)),
        archive_revision=revision, archived_builder_sha256=native.ARCHIVED_BUILDER_SHA256,
        atlas_sha256=native.ATLAS_SHA256, model_sha256={kind: item[1] for kind, item in native.MODELS.items()},
        seconds=perf_counter()-start,
    ))


if __name__ == "__main__":
    main()
