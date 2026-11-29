"""Cache frozen DA2 inverse depth and MoGe normals from Front100 RGB only."""

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import numpy as np
from PIL import Image, __version__ as pillow_version

from evaluation.pretrained_normal_audit import DEPTH_SHA256, NORMAL_SHA256, OFFSET, STRIDE, sampled_field
from training.dataset import digest


DATASET = "floating-front-100-v1"
RELEASE_SHA256 = "f3e416acdbd6e0fa171260997fcdf62a86bc0c42c001d3a16d13e3f0e3c01187"
LEGACY_REVISION = "fb1c5e76d3ac0a51cbe00b277de9b51a19db17e9"
MODELS = {"depth": ("depth-v2-small-uint8.onnx", DEPTH_SHA256), "normal": ("moge-2-vits.onnx", NORMAL_SHA256)}
NATIVE_SIZE = (1440, 900)
FIELD_SHAPES = {"depth": (225, 360), "normal": (225, 360, 3)}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def verify_snapshot(snapshot, release, frames):
    if digest(release) != RELEASE_SHA256 or snapshot["release_manifest_sha256"] != RELEASE_SHA256:
        raise ValueError("Snapshot and staged manifest must match the pinned Front100 release")
    official = read(release)
    if official["dataset"] != DATASET:
        raise ValueError("Unexpected staged dataset")
    reference = {entry["id"]: entry for entry in official["frames"]}
    entries = snapshot["frames"]
    families = Counter(entry["family"] for entry in entries)
    if len(families) != 12 or set(families.values()) != {2} or len({entry["id"] for entry in entries}) != 24:
        raise ValueError("Expected the frozen 24-frame, 12-family transfer snapshot")
    for entry in entries:
        name = entry["id"]
        if Path(name).name != name or name in (".", "..") or entry["split"] not in ("train", "validation"):
            raise ValueError(f"Use only safe identifiers in the non-sealed release splits: {name}")
        row = reference[name]
        if (row["condition"], row["lighting"], row["split"]) != ("full", "noon", entry["split"]):
            raise ValueError(f"Expected a matching non-sealed full-block/noon release row: {name}")
        if entry["family"] != row["family"] or entry["files"] != row["files"]:
            raise ValueError(f"Snapshot row differs from the official release: {name}")
        if read(frames / name / "frame.json") != row:
            raise ValueError(f"Staged frame receipt differs from the official release: {name}")
    return entries


def verify_rgb(frames, entries):
    selected = []
    for entry in entries:
        rgb = frames / entry["id"] / "rgb.png"
        expected = entry["files"]["rgb.png"]
        if digest(rgb) != expected:
            raise ValueError(f"Staged RGB hash changed: {rgb}")
        selected.append((rgb, entry["id"], expected))
    return selected


def check_field(kind, value):
    if value.shape != FIELD_SHAPES[kind] or value.dtype != np.float32 or not np.isfinite(value).all():
        raise ValueError(f"Unexpected sampled {kind} field")


def sampled_maps(image, infer):
    arrays = {}
    seconds = {}
    for kind in MODELS:
        start = perf_counter()
        raw = infer(image, kind)
        if kind == "normal":
            value = np.stack([sampled_field(raw[..., axis], NATIVE_SIZE) for axis in range(3)], axis=-1)
        else:
            value = sampled_field(raw, NATIVE_SIZE)
        check_field(kind, value)
        arrays[kind] = value
        seconds[f"{kind}_seconds"] = perf_counter() - start
    return arrays, seconds


def update_receipt(path, receipt):
    pending = path.with_suffix(".json.tmp")
    pending.write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    pending.replace(path)


def prepare_cache(out, configuration, sources, resume):
    path = out / "receipt.json"
    if not out.exists():
        out.mkdir(parents=True, exist_ok=False)
        receipt = dict(**configuration, frames=[], complete=False)
        update_receipt(path, receipt)
        return path, receipt
    if not resume:
        raise ValueError("Use a fresh private output directory or --resume")
    receipt = read(path)
    if any(receipt.get(key) != expected for key, expected in configuration.items()):
        raise ValueError("Resume cache provenance differs from this request")
    rows = receipt["frames"]
    if len(rows) > len(sources) or (receipt["complete"] and len(rows) != len(sources)):
        raise ValueError("Resume cache has inconsistent frame coverage")
    for row, (_, name, rgb_hash) in zip(rows, sources):
        field = out / f"{name}.npz"
        if (row["id"], row["rgb_sha256"], row["field_sha256"]) != (name, rgb_hash, digest(field)):
            raise ValueError(f"Resume field differs from its verified receipt: {name}")
        with np.load(field, allow_pickle=False) as data:
            for kind in MODELS:
                check_field(kind, data[kind])
    return path, receipt


def cache(args):
    started = perf_counter()
    frames = args.fixture_root / "frames" / DATASET
    entries = verify_snapshot(read(args.snapshot), frames / "manifest.json", frames)
    if args.limit is not None and not 1 <= args.limit <= len(entries):
        raise ValueError("Smoke prefix size must fall within the frozen snapshot")
    sources = verify_rgb(frames, entries[:args.limit])
    revision = subprocess.check_output(["git", "-C", str(args.legacy), "rev-parse", "HEAD"], text=True).strip()
    if revision != LEGACY_REVISION:
        raise ValueError("Use the pinned archived reconstruction checkout")

    sys.dont_write_bytecode = True
    for path in (args.runtime / "onnxruntime-1.23.2", args.runtime / "opencv-4.12.0.88", args.legacy):
        sys.path.insert(0, str(path))
    from engine import surface_fields
    import onnxruntime as ort

    surface_fields.SETTINGS["threads"] = args.threads
    for kind, (expected_name, expected_sha) in MODELS.items():
        env, name, model_sha = surface_fields.MODELS[kind]
        if (name, model_sha) != (expected_name, expected_sha):
            raise ValueError(f"Unexpected archived {kind} model")
        model_path = args.runtime / "surface-models" / name
        os.environ[env] = str(model_path)
        net = surface_fields.session(kind, model_path)
        if net.get_providers() != ["CPUExecutionProvider"]:
            raise ValueError("Expected CPU-only ONNX inference")
    configuration = dict(
        snapshot_sha256=digest(args.snapshot), release_manifest_sha256=RELEASE_SHA256,
        model_sha256={kind: value[1] for kind, value in MODELS.items()},
        model_name={kind: value[0] for kind, value in MODELS.items()}, legacy_revision=revision,
        threads=args.threads, frame_limit=args.limit,
        preprocessing=dict(archived_inference=dict(surface_fields.SETTINGS), native_size=list(NATIVE_SIZE),
                           native_resize="PIL bilinear per float32 channel", sample_stride=STRIDE, sample_offset=OFFSET,
                           dtype="float32", output_shapes={kind: list(shape) for kind, shape in FIELD_SHAPES.items()},
                           renormalize_normals=False),
        source_sha256=dict(cache=digest(Path(__file__)), archived_infer=digest(Path(surface_fields.__file__)),
                          sampled_field=digest(Path(sampled_field.__code__.co_filename))),
        onnxruntime=ort.__version__, pillow=pillow_version, numpy=np.__version__,
    )
    receipt_path, receipt = prepare_cache(args.out, configuration, sources, args.resume)
    if receipt["complete"]:
        print(f"Verified {len(sources)} completed fields", flush=True)
        return
    prior_seconds = receipt.get("elapsed_seconds", 0.0)
    rows = receipt["frames"]
    for rgb, name, rgb_hash in sources[len(rows):]:
        with Image.open(rgb) as image:
            if image.size != NATIVE_SIZE:
                raise ValueError(f"Unexpected native image dimensions: {name}")
            arrays, timings = sampled_maps(image, surface_fields.infer)
        field = args.out / f"{name}.npz"
        partial = field.with_suffix(".npz.tmp")
        with partial.open("wb") as handle:
            np.savez_compressed(handle, **arrays)
        partial.replace(field)
        rows.append(dict(id=name, rgb_sha256=rgb_hash, field_sha256=digest(field), **timings))
        receipt.update(elapsed_seconds=prior_seconds + perf_counter() - started)
        update_receipt(receipt_path, receipt)
        print(f"{len(rows)}/{len(sources)} {name}: depth {timings['depth_seconds']:.2f}s, "
              f"normal {timings['normal_seconds']:.2f}s", flush=True)
    receipt.update(complete=True, elapsed_seconds=prior_seconds + perf_counter() - started)
    update_receipt(receipt_path, receipt)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("fixture-root", "snapshot", "legacy", "runtime", "out"):
        parser.add_argument("--" + name, type=lambda path: Path(path).resolve(), required=True)
    parser.add_argument("--threads", type=int, choices=(1, 2), default=2)
    parser.add_argument("--limit", type=int, help="Cache only a prefix for isolated smoke verification")
    parser.add_argument("--resume", action="store_true", help="Verify and resume this exact private cache")
    cache(parser.parse_args())


if __name__ == "__main__":
    main()
