"""Capture the training probe's frozen encoder features on the pinned Front 100 panel."""

import argparse
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
from PIL import Image

from evaluation.cache_frozen_depth_features import CHANNELS, ENCODER_FEATURE, PATCH_SIZE, load_session
from evaluation.cache_front100_vision import DATASET, DEPTH_SHA256, NATIVE_SIZE, read, verify_rgb, verify_snapshot
from evaluation.pretrained_normal_audit import sampled_field
from training.dataset import digest


SNAPSHOT_SHA256 = "83b91b130c77d0d22c34562108e367ef18fcf807d81ad8442a9836235251149a"
ARCHIVED_CACHE_SHA256 = "9421307d6b14aa4f038a655a8bdacf362da7830e9fd8405dc2e024c4e0eac2c8"


def run(args):
    import onnxruntime as ort

    start = perf_counter()
    sys.path.insert(0, str(args.legacy))
    from benchmark.depth_probe import preprocess

    if digest(args.snapshot) != SNAPSHOT_SHA256:
        raise ValueError("Use the exact frozen nonsealed ruler panel")
    root = args.fixture_root / "frames" / DATASET
    entries = verify_snapshot(read(args.snapshot), root / "manifest.json", root)
    sources = verify_rgb(root, entries)
    receipt_path = args.archived_cache / "receipt.json"
    if digest(receipt_path) != ARCHIVED_CACHE_SHA256:
        raise ValueError("Archived Front 100 depth field cache changed")
    original = read(receipt_path)
    archived = {row["id"]: row for row in original["frames"]}
    if archived.keys() != {entry["id"] for entry in entries}:
        raise ValueError("Archived cache does not cover the frozen panel")
    model = args.probe_features / "depth-v2-small-encoder-output.onnx"
    probe_receipt = args.probe_features / "train" / "receipt.json"
    probe = read(probe_receipt)
    preprocessing_sha256 = digest(Path(preprocess.__code__.co_filename))
    if (digest(model), preprocessing_sha256, ort.__version__, probe["model_sha256"]) != (
            probe["instrumented_sha256"], probe["preprocessing_sha256"], probe["onnxruntime"], DEPTH_SHA256):
        raise ValueError("Transfer feature model or preprocessing differs from fitting")
    session = load_session(model, probe["threads"])
    args.out.mkdir(parents=True, exist_ok=False)
    rows = []
    for rgb, name, rgb_sha in sources:
        with Image.open(rgb) as image:
            if image.size != NATIVE_SIZE:
                raise ValueError(f"Unexpected native RGB size: {name}")
            inputs = preprocess(image.convert("RGB"))
        raw, tokens = session.run(["predicted_depth", ENCODER_FEATURE], {"pixel_values": inputs})
        expected = args.archived_cache / f"{name}.npz"
        field = archived[name]
        if field["rgb_sha256"] != rgb_sha or digest(expected) != field["field_sha256"]:
            raise ValueError(f"Archived source field differs: {name}")
        with np.load(expected, allow_pickle=False) as data:
            depth = data["depth"]
        sampled = sampled_field(raw[0], NATIVE_SIZE)
        if sampled.shape != depth.shape or sampled.dtype != depth.dtype or sampled.tobytes() != depth.tobytes():
            raise ValueError(f"Instrumented graph changed the archived scalar depth: {name}")
        height, width = (side // PATCH_SIZE for side in inputs.shape[-2:])
        if tokens.shape != (1, height * width + 1, CHANNELS) or not np.isfinite(tokens).all():
            raise ValueError(f"Unexpected frozen spatial encoder shape for {name}")
        output = args.out / f"{name}.npy"
        np.save(output, tokens[0, 1:].reshape(height, width, CHANNELS), allow_pickle=False)
        rows.append(dict(id=name, rgb_sha256=rgb_sha, archived_field_sha256=field["field_sha256"],
                         input_shape=list(inputs.shape), feature_sha256=digest(output)))
        print(f"{len(rows)}/{len(sources)} {name}: archived scalar depth byte-identical", flush=True)
    receipt = dict(snapshot_sha256=SNAPSHOT_SHA256, archived_cache_sha256=ARCHIVED_CACHE_SHA256,
                   frozen_probe_feature_receipt_sha256=digest(probe_receipt), model_sha256=DEPTH_SHA256,
                   feature=ENCODER_FEATURE, instrumented_sha256=digest(model),
                   preprocess_sha256=preprocessing_sha256, runtime=ort.__version__, threads=probe["threads"],
                   source_cache_code_sha256=digest(Path(__file__)), elapsed_seconds=perf_counter() - start,
                   frames=rows)
    with (args.out / "receipt.json").open("x", encoding="utf-8") as handle:
        json.dump(receipt, handle, indent=2, allow_nan=False)
        handle.write("\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("fixture-root", "snapshot", "legacy", "archived-cache", "probe-features", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
