"""Audit the material vocabulary and coordinate range of frozen checkpoints."""
import argparse
import json
from pathlib import Path

import torch

from training.dataset import digest, frame


def audit(root, snapshot, split, checkpoints):
    entries = json.loads(snapshot.read_text(encoding="utf-8"))["frames"]
    models = []
    for path in checkpoints:
        saved = torch.load(path, weights_only=True, map_location="cpu")
        models.append(dict(checkpoint=path.name, sha256=digest(path),
                           materials=set(saved["materials"]),
                           coordinate_sizes=saved.get("coordinate_sizes"), frames=[]))
    for entry in entries:
        _, _, visible = frame(root, entry, split)
        blocks = {tuple(block["xyz_world"]): block["block_id"] for block in visible.values()}
        coordinates = list(zip(*blocks))
        minimum = [min(axis) for axis in coordinates]
        for model in models:
            sizes = model["coordinate_sizes"]
            absent = set(blocks.values()) - model["materials"]
            inside = (sum(all(p - origin < limit for p, origin, limit in zip(pos, minimum, sizes))
                          for pos in blocks) if sizes is not None else None)
            model["frames"].append(dict(id=entry["id"], family=entry["family"], visible=len(blocks),
                                        visible_in_vocabulary=sum(b not in absent for b in blocks.values()),
                                        absent_ids=sorted(absent), in_coordinate_range_at_training_origin=inside))
    for model in models:
        model["materials"] = sorted(model["materials"])
    return dict(snapshot_sha256=digest(snapshot), split=split, checkpoints=models)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "snapshot", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--checkpoints", type=Path, nargs="+", required=True)
    parser.add_argument("--split", choices=("train", "validation"), default="validation")
    args = parser.parse_args()
    result = audit(args.root, args.snapshot, args.split, args.checkpoints)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as output:
        json.dump(result, output, indent=2)
        output.write("\n")
