"""Cache frozen archived inverse-depth inference from RGB alone."""
import argparse
import json
import os
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
from PIL import Image

from training.dataset import digest


def cache(root, snapshot, legacy, runtime, out):
    os.environ["MINECRAFT_DEPTH_ONNX"] = str(runtime/"surface-models/depth-v2-small-uint8.onnx")
    sys.dont_write_bytecode = True
    for path in (runtime/"onnxruntime-1.23.2", runtime/"opencv-4.12.0.88", legacy):
        sys.path.insert(0, str(path))
    from engine import surface_fields

    surface_fields.SETTINGS["threads"] = 2
    manifest = json.loads(snapshot.read_text())
    split = manifest.get("producer_split", "train")
    if split not in ("train", "validation"):
        raise ValueError("Source depth cache requires a non-sealed manifest")
    entries = manifest["frames"]
    out.mkdir(parents=True, exist_ok=False)
    rows = []
    for entry in entries:
        folder = root/"frames"/entry["id"]
        receipt = folder/"frame.json"
        if digest(receipt) != entry["frame_sha256"]:
            raise ValueError(receipt)
        record = json.loads(receipt.read_text())
        rgb = folder/"rgb.png"
        source = digest(rgb)
        if (record["id"], record["family"], record["split"], record["files"]["rgb.png"]) != (
                entry["id"], entry["family"], split, source):
            raise ValueError(rgb)
        path = out/(entry["id"]+".npz")
        start = perf_counter()
        with Image.open(rgb) as image:
            depth = surface_fields.infer(image, "depth")
        np.savez_compressed(path, value=depth)
        rows.append(dict(id=entry["id"], rgb_sha256=source, depth_sha256=digest(path),
                         seconds=perf_counter()-start))
        print(entry["id"], flush=True)
    summary = dict(snapshot_sha256=digest(snapshot), frames=rows, threads=2,
                   model_sha256=surface_fields.MODELS["depth"][2])
    (out/"receipt.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "snapshot", "legacy", "runtime", "out"):
        parser.add_argument("--" + key, required=True, type=lambda path: Path(path).resolve())
    args = parser.parse_args()
    cache(args.root, args.snapshot, args.legacy, args.runtime, args.out)
