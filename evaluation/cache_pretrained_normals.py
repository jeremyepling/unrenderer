"""Cache pinned CPU MoGe normals from the frozen train or secondary RGB manifest."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import numpy as np
from PIL import Image, __version__ as pillow_version

from evaluation.pretrained_normal_audit import NORMAL_SHA256, OFFSET, STRIDE, sampled_field
from training.dataset import digest


LEGACY_REVISION = "fb1c5e76d3ac0a51cbe00b277de9b51a19db17e9"
COHORTS = {
    "e9a61164ddc1024ca535bfb65849b75fe7f6fe95353e6db813e5dfd693986c75": ("train", "train", 48),
    "e413583f535ea2d907784b5e52d40a354c2876486d2cfc51e8f57fc3439e459d": ("secondary", "validation", 16),
}
NATIVE_SIZE = (1440, 900)
SAMPLED_SHAPE = (225, 360, 3)


def source_receipts(root, manifest):
    sources = []
    seen = set()
    for entry in manifest["frames"]:
        name = entry["id"]
        if Path(name).name != name or name in (".", "..") or name in seen:
            raise ValueError(f"Invalid or duplicate frame identifier: {name}")
        seen.add(name)
        folder = root / "frames" / name
        receipt = folder / "frame.json"
        if digest(receipt) != entry["frame_sha256"]:
            raise ValueError(f"Frame receipt changed: {name}")
        record = json.loads(receipt.read_text(encoding="utf-8"))
        rgb = folder / "rgb.png"
        rgb_sha256 = digest(rgb)
        if (record["id"], record["family"], record["split"], record["files"]["rgb.png"]) != (
                name, entry["family"], manifest["producer_split"], rgb_sha256):
            raise ValueError(f"Frame, family, producer split or RGB changed: {name}")
        sources.append((rgb, {**entry, "rgb_sha256": rgb_sha256}))
    return sources


def cache(args):
    start = perf_counter()
    snapshot = args.snapshot.read_bytes()
    snapshot_sha256 = digest(args.snapshot)
    if snapshot_sha256 not in COHORTS:
        raise ValueError("Use the pinned train or secondary manifest")
    role, split, count = COHORTS[snapshot_sha256]
    manifest = json.loads(snapshot)
    if manifest["producer_split"] != split or len(manifest["frames"]) != count:
        raise ValueError("Unexpected manifest split or frame count")
    revision = subprocess.check_output(["git", "-C", str(args.legacy), "rev-parse", "HEAD"], text=True).strip()
    if revision != LEGACY_REVISION:
        raise ValueError("Use the pinned archived reconstruction checkout")
    if args.out.exists():
        raise ValueError("Use a fresh private output directory")
    sources = source_receipts(args.root, manifest)

    sys.dont_write_bytecode = True
    for path in (args.runtime / "onnxruntime-1.23.2", args.runtime / "opencv-4.12.0.88", args.legacy):
        sys.path.insert(0, str(path))
    from engine import surface_fields
    import onnxruntime as ort

    key, model_name, model_sha256 = surface_fields.MODELS["normal"]
    model_path = args.runtime / "surface-models" / model_name
    if model_name != "moge-2-vits.onnx" or model_sha256 != NORMAL_SHA256:
        raise ValueError("Unexpected archived normal model")
    os.environ[key] = str(model_path)
    surface_fields.SETTINGS["threads"] = args.threads
    net = surface_fields.session("normal", model_path)
    if net.get_providers() != ["CPUExecutionProvider"]:
        raise ValueError("Expected CPU-only ONNX normal inference")

    args.out.mkdir(parents=True, exist_ok=False)
    rows = []
    for rgb, entry in sources:
        frame_start = perf_counter()
        with Image.open(rgb) as image:
            if image.size != NATIVE_SIZE:
                raise ValueError(f"Unexpected RGB dimensions: {rgb}")
            raw = surface_fields.infer(image, "normal")
        value = np.stack([sampled_field(raw[..., axis], NATIVE_SIZE) for axis in range(3)], axis=-1)
        if value.shape != SAMPLED_SHAPE or value.dtype != np.float32 or not np.isfinite(value).all():
            raise ValueError(f"Invalid sampled normal field: {rgb}")
        path = args.out / f"{entry['id']}.npz"
        with path.open("xb") as handle:
            np.savez_compressed(handle, value=value)
        rows.append(dict(**entry, normal_sha256=digest(path), raw_shape=list(raw.shape),
                         seconds=perf_counter() - frame_start))
        print(f"{role} {len(rows)}/{count} {entry['id']} {rows[-1]['seconds']:.2f}s", flush=True)

    receipt = dict(
        snapshot_sha256=snapshot_sha256, role=role, producer_split=split, model_name=model_name,
        model_sha256=model_sha256, legacy_revision=revision, threads=args.threads,
        source_sha256={"cache": digest(Path(__file__)), "archived_infer": digest(Path(surface_fields.__file__)),
                       "normal_sampler": digest(Path(sampled_field.__code__.co_filename))},
        preprocessing=dict(provider=net.get_providers()[0], normal_max_side=surface_fields.SETTINGS["normal_max_side"],
                           normal_tokens=surface_fields.SETTINGS["normal_tokens"],
                           input_resize=surface_fields.SETTINGS["normal_resize"],
                           native_resize="PIL bilinear per float32 channel", native_size=NATIVE_SIZE,
                           sample_offset=OFFSET, sample_stride=STRIDE, shape=SAMPLED_SHAPE,
                           dtype="float32", layout="HWC", renormalized_after_resize=False),
        onnxruntime=ort.__version__, numpy=np.__version__, pillow=pillow_version,
        elapsed_seconds=perf_counter() - start, frames=rows,
    )
    with (args.out / "receipt.json").open("x", encoding="utf-8") as handle:
        json.dump(receipt, handle, indent=2, allow_nan=False)
        handle.write("\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "snapshot", "legacy", "runtime", "out"):
        parser.add_argument(f"--{name}", type=lambda path: Path(path).resolve(), required=True)
    parser.add_argument("--threads", type=int, choices=(1, 2), default=2)
    args = parser.parse_args()
    cache(args)


if __name__ == "__main__":
    main()
