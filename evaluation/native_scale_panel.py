"""Freeze and prepare the native full-block paired-distance scale panel."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from math import cos, radians, sin
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import numpy as np

from evaluation.cache_front100_vision import LEGACY_REVISION, MODELS, check_field
from evaluation.pretrained_normal_audit import sampled_field
from evaluation.texture_metric_scale import chart_convention, read, write_receipt
from training.dataset import digest


DATASET = "visible-block-training-v1"
PLAN_SHA256 = "f0ca35963502b77c8777c6f2264c331d67ca89e70ee560bb2728fcee63d3fb36"
ATLAS_SHA256 = "f33529ac90984827e82bf8720d8bd122e11f1386fb6c49a70379437a3c4c54a2"
ARCHIVED_BUILDER_SHA256 = "b30add7dec62871ce68b7a94a9211c1ca3895a5bfd07a91a1a020b299af92513"
NATIVE_SIZE = (1440, 900)
NONSEALED = ("train", "validation")
NEAR_MAX_BLOCKS = 18.0
FAR_MIN_BLOCKS = 23.0
SELECTION_SALT = b"unrenderer-native-paired-scale-v1\0"


def check(path, expected):
    if digest(path) != expected:
        raise ValueError(f"Frozen file changed: {path}")


def camera_range(record, camera):
    yaw, pitch = map(radians, camera["yaw_pitch_deg"])
    forward = np.asarray((-sin(yaw) * cos(pitch), -sin(pitch), cos(yaw) * cos(pitch)))
    dims = np.asarray(record["dimensions"], dtype=np.float64)
    center = np.asarray(record["origin_world"]) + dims / 2
    depth = float(np.dot(center - camera["eye_world"], forward))
    extent = float(np.dot(dims / 2, np.abs(forward)))
    if depth - extent <= 0:
        raise ValueError("The capture bounds must be in front of the recorded camera")
    return depth, [depth - extent, depth + extent]


def candidate(root, entry, roles):
    name = entry["id"]
    folder = root / "frames" / name
    frame_path = folder / "frame.json"
    raw = frame_path.read_bytes()
    row = json.loads(raw)
    if any(row[key] != entry[key] for key in ("id", "family", "layout", "split", "lighting")):
        raise ValueError(f"Saved frame differs from its nonsealed capture plan: {name}")
    if row["counts"]["visible_decorative_blocks"] or not row["framing"]["accepted"]:
        return None
    if (row["dataset"], row["version"], tuple(row["framing"]["image_size"])) != (DATASET, "26.3", NATIVE_SIZE):
        raise ValueError(f"Unexpected native fixture contract: {name}")
    camera_path = folder / "camera.json"
    check(camera_path, row["files"]["camera.json"])
    camera = read(camera_path)
    if camera["id"] != name or tuple(camera["image_size"]) != NATIVE_SIZE:
        raise ValueError(f"Measured camera differs from the selected native RGB: {name}")
    midpoint, bounds = camera_range(row, camera)
    return dict(id=name, family=row["family"], layout=row["layout"], split=row["split"],
                previous_family_role=roles[row["family"]], visible_blocks=row["counts"]["visible_blocks"],
                frame_sha256=sha256(raw).hexdigest(), files=row["files"], angle=row["angle"],
                midpoint_forward_blocks=midpoint, bounding_extent_forward_blocks=bounds)


def freeze(args):
    plan_path = args.root / "plan.json"
    check(plan_path, PLAN_SHA256)
    plan = read(plan_path)
    entries = [row for batch in plan["batches"] for row in batch if row["split"] in NONSEALED]
    layouts_by_id = {row["id"]: row["layout"] for row in entries}
    paths = sorted((*args.datasets.glob("camera-relative/*.json"), *args.datasets.glob("pilot-01/*.json")))
    previous = {path: read(path)["frames"] for path in paths}
    used_layouts = {layouts_by_id[row["id"]] for rows in previous.values() for row in rows
                    if row["id"] in layouts_by_id}
    roles = {row["family"]: path.stem for path, rows in previous.items()
             if path.parent.name == "camera-relative" and path.stem in ("development", "secondary")
             for row in rows}
    fitting = {row["family"] for row in previous[args.datasets / "camera-relative/train.json"]}
    if len(fitting) != 24 or len(roles) != 16 or fitting & roles.keys():
        raise ValueError("Expected 16 prior development family IDs disjoint from the 24 camera-fit families")
    noon = [row for row in entries if row["lighting"] == "noon"]
    eligible = [row for row in noon if row["family"] in roles and row["layout"] not in used_layouts]
    with ThreadPoolExecutor(max_workers=8) as pool:
        rows = [row for row in pool.map(lambda entry: candidate(args.root, entry, roles), eligible)
                if row is not None]

    def key(row):
        return sha256(SELECTION_SALT + row["id"].encode()).digest()

    groups = defaultdict(list)
    for row in rows:
        groups[row["family"]].append(row)
    frames = []
    for family, values in sorted(groups.items()):
        near = sorted((row for row in values if row["midpoint_forward_blocks"] <= NEAR_MAX_BLOCKS), key=key)
        far = sorted((row for row in values if row["midpoint_forward_blocks"] >= FAR_MIN_BLOCKS), key=key)
        pair = next(((left, right) for left in near for right in far if left["layout"] != right["layout"]), None)
        if pair is not None:
            frames += [dict(distance_slice=slice_name, **row) for slice_name, row in zip(("near", "relative_far"), pair)]
    role_counts = Counter(row["previous_family_role"] for row in frames)
    if (len(frames), len({row["layout"] for row in frames}), dict(role_counts)) != (
            24, 24, {"development": 12, "secondary": 12}):
        raise ValueError(f"Expected 24 distinct full-block layouts in a balanced 12-family panel: {role_counts}")
    receipt = dict(dataset=DATASET, plan_sha256=PLAN_SHA256, accepted_splits=NONSEALED,
                   selection="Hash-ranked distinct layout pair per fit-disjoint prior development family, "
                             "first near and then relative-far. Use only accepted full-block noon captures.",
                   near_max_blocks=NEAR_MAX_BLOCKS, relative_far_min_blocks=FAR_MIN_BLOCKS,
                   salt=SELECTION_SALT[:-1].decode(), salt_delimiter_zero=True,
                   previous_snapshot_sha256={path.as_posix(): digest(path) for path in paths},
                   previous_layouts_excluded=len(used_layouts),
                   prior_camera_fit_families=sorted(fitting), available_frames=dict(
                       nonsealed=len(entries), noon=len(noon), candidate_noon=len(eligible),
                       candidate_noon_full_block=len(rows)),
                   candidate_midpoint_forward_range_blocks=[
                       min(row["midpoint_forward_blocks"] for row in rows),
                       max(row["midpoint_forward_blocks"] for row in rows)],
                   candidate_maximum_bounding_extent_forward_blocks=max(
                       row["bounding_extent_forward_blocks"][1] for row in rows), frames=frames)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as handle:
        json.dump(receipt, handle, indent=2, allow_nan=False)
        handle.write("\n")
    for slice_name in ("near", "relative_far"):
        values = [row["midpoint_forward_blocks"] for row in frames if row["distance_slice"] == slice_name]
        print(f"{slice_name}: {len(values)} layouts, {min(values):.2f} to {max(values):.2f} blocks", flush=True)
    print(f"Frozen native scale panel: {digest(args.out)}", flush=True)


def sampled_maps(folder, rgb_sha):
    field_dir = folder / "fields"
    receipt = read(field_dir / "receipt.json")
    if (receipt["source_sha256"], receipt["model_sha256"]) != (rgb_sha, {k: v[1] for k, v in MODELS.items()}):
        raise ValueError(f"Archived chart fields use different source or weights: {folder}")
    sampled = {}
    for kind in MODELS:
        path = field_dir / f"{kind}.npz"
        check(path, receipt["fields_sha256"][kind])
        with np.load(path, allow_pickle=False) as data:
            raw = data["value"]
        value = (sampled_field(raw, NATIVE_SIZE) if kind == "depth" else
                 np.stack([sampled_field(raw[..., axis], NATIVE_SIZE) for axis in range(3)], axis=-1))
        check_field(kind, value)
        sampled[kind] = value
    return sampled


def cache(args):
    start = perf_counter()
    panel = read(args.snapshot)
    if panel["dataset"] != DATASET or panel["plan_sha256"] != PLAN_SHA256 or len(panel["frames"]) != 24:
        raise ValueError("Use the frozen native scale panel")
    revision = subprocess.check_output(["git", "-C", str(args.legacy), "rev-parse", "HEAD"], text=True).strip()
    if revision != LEGACY_REVISION:
        raise ValueError("Use the same archived chart producer revision as the Front 100 comparison")
    check(args.atlas / "atlas.json", ATLAS_SHA256)
    sys.dont_write_bytecode = True
    for path in (args.runtime / "onnxruntime-1.23.2", args.runtime / "opencv-4.12.0.88", args.legacy):
        sys.path.insert(0, str(path))
    import training
    training.__path__.append(str(args.legacy / "training"))
    from engine import surface_fields
    from engine.floating import build

    check(Path(build.__code__.co_filename), ARCHIVED_BUILDER_SHA256)
    os.environ["MCIR_PREPARED_ATLAS_26_3"] = str(args.atlas)
    for kind, (filename, model_sha) in MODELS.items():
        env, expected_file, expected_sha = surface_fields.MODELS[kind]
        if (filename, model_sha) != (expected_file, expected_sha):
            raise ValueError(f"Unexpected archived source model: {kind}")
        model_path = args.runtime / "surface-models" / filename
        check(model_path, model_sha)
        os.environ[env] = str(model_path)
    surface_fields.SETTINGS["threads"] = 2
    settings = dict(snapshot_sha256=digest(args.snapshot), legacy_revision=revision,
                    atlas_sha256=ATLAS_SHA256, archived_builder_sha256=ARCHIVED_BUILDER_SHA256,
                    model_sha256={k: v[1] for k, v in MODELS.items()},
                    preprocessing=dict(surface_fields.SETTINGS), cache_code_sha256=digest(Path(__file__)))
    args.out.mkdir(parents=True, exist_ok=False)
    rows = []
    path = args.out / "receipt.json"
    order = sorted(panel["frames"], key=lambda row: (row["family"], row["distance_slice"]))
    for row in order:
        name = row["id"]
        if row["split"] not in NONSEALED or Path(name).name != name:
            raise ValueError("Use only safe nonsealed frame IDs")
        source_dir = args.root / "frames" / name
        check(source_dir / "frame.json", row["frame_sha256"])
        rgb = source_dir / "rgb.png"
        rgb_sha = row["files"]["rgb.png"]
        check(rgb, rgb_sha)
        output = args.out / name
        measured = perf_counter()
        build(rgb, output)
        chart = output / "charts.json"
        packet = read(chart)
        chart_convention(packet, rgb_sha)
        field = args.out / f"{name}.npz"
        with field.open("xb") as handle:
            np.savez_compressed(handle, **sampled_maps(output, rgb_sha))
        rows.append(dict(id=name, rgb_sha256=rgb_sha, charts_sha256=digest(chart),
                         field_sha256=digest(field), chart_count=len(packet["charts"]),
                         seconds=perf_counter() - measured))
        write_receipt(path, dict(**settings, complete=len(rows) == len(order),
                                 frames=rows, elapsed_seconds=perf_counter() - start))
        print(f"{len(rows)}/{len(order)} {name}: {rows[-1]['chart_count']} charts; {rows[-1]['seconds']:.1f}s", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    freeze_args = commands.add_parser("freeze")
    for name in ("root", "datasets", "out"):
        freeze_args.add_argument(f"--{name}", type=Path, required=True)
    cache_args = commands.add_parser("cache")
    for name in ("root", "snapshot", "legacy", "runtime", "atlas", "out"):
        cache_args.add_argument(f"--{name}", type=lambda value: Path(value).resolve(), required=True)
    args = parser.parse_args()
    (freeze if args.command == "freeze" else cache)(args)


if __name__ == "__main__":
    main()
