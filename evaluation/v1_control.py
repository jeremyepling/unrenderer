"""Run archived Appearance Grid on the family-held-out screenshots as an external control."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from time import perf_counter

from evaluation.score import score
import training
from training.dataset import digest, frame


def replay(root, train, development, legacy, runtime, atlas, out, limit, calibration):
    train_rows = json.loads(train.read_text())["frames"]
    dev_rows = json.loads(development.read_text())["frames"]
    if calibration:
        if not all(row in train_rows for row in dev_rows):
            raise ValueError("The calibration views must come from the fitting cohort")
    elif {r["family"] for r in train_rows} & {r["family"] for r in dev_rows}:
        raise ValueError("The camera pilot families must be disjoint")
    revision = subprocess.check_output(["git", "-C", str(legacy), "rev-parse", "HEAD"],
                                       text=True).strip()
    if revision != "fb1c5e76d3ac0a51cbe00b277de9b51a19db17e9":
        raise ValueError("Select the pinned archived Appearance Grid source")
    out.mkdir(parents=True, exist_ok=False)
    for name in ("MINECRAFT_MOGE_ONNX", "MINECRAFT_DEPTH_ONNX"):
        artifact = {"MINECRAFT_MOGE_ONNX": "moge-2-vits.onnx",
                    "MINECRAFT_DEPTH_ONNX": "depth-v2-small-uint8.onnx"}[name]
        os.environ[name] = str(runtime / "surface-models" / artifact)
    os.environ["MCIR_PREPARED_ATLAS_26_3"] = str(atlas)
    sys.dont_write_bytecode = True
    for path in (runtime/"onnxruntime-1.23.2", runtime/"opencv-4.12.0.88", legacy):
        sys.path.insert(0, str(path))
    training.__path__.append(str(legacy / "training"))
    from benchmark.mask_blocks import decoded_pack
    from engine.floating import build

    rows = []
    for entry in dev_rows[:limit]:
        path, _, visible = frame(root, entry, "train")
        case = out / entry["id"]
        case.mkdir()
        image = case / "screenshot.png"
        shutil.copyfile(path, image)
        start = perf_counter()
        build(image, case / "build")
        pack = case / "build/reconstruction.zip"
        decoded = decoded_pack(pack)
        blocks = [{"xyz": xyz, "block_id": material} for xyz, material in decoded.items()]
        row = dict(id=entry["id"], family=entry["family"], rgb_sha256=digest(image),
                   pack_sha256=digest(pack), seconds=perf_counter()-start,
                   **score({"blocks": blocks}, visible))
        rows.append(row)
        print(json.dumps(row), flush=True)
    return dict(revision=revision, train_sha256=digest(train), development_sha256=digest(development),
                calibration=calibration,
                atlas_sha256=digest(atlas/"atlas.json"), frames=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "train", "development", "legacy", "runtime", "atlas", "out"):
        parser.add_argument("--" + name, type=lambda path: Path(path).resolve(), required=True)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--calibration", action="store_true")
    args = parser.parse_args()
    result = replay(args.root, args.train, args.development, args.legacy,
                    args.runtime, args.atlas, args.out, args.limit, args.calibration)
    (args.out / "scores.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
