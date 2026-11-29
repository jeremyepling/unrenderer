"""Measure available photographed-block votes using reference owner and origin labels."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from training.dataset import digest, frame, targets
from training.train import owner_edges
from unrenderer.native import NativeReader, native_rgb


@torch.inference_mode()
def analyze(root, snapshot, checkpoint):
    torch.set_num_threads(1)
    saved = torch.load(checkpoint, weights_only=True, map_location="cpu")
    if saved["version"] != 2:
        raise ValueError("Expected the native reader checkpoint")
    model = NativeReader(len(saved["materials"]))
    model.load_state_dict(saved["weights"])
    model.eval()
    vocabulary = {name: i + 1 for i, name in enumerate(saved["materials"])}
    rows = []
    for entry in json.loads(snapshot.read_text())["frames"]:
        rgb, owners, visible = frame(root, entry, "train")
        size = tuple(saved["size"])
        target_ids, target_xyz = targets(owners, visible, size, vocabulary)
        owner = owner_edges(owners, visible, size).numpy()
        logits, xyz, _ = model(native_rgb(rgb)[None])
        ids = logits[0].argmax(0).numpy()
        exact = (xyz[0].round().numpy() == target_xyz).all(axis=0)
        positive = ids > 0
        on_block = owner > 0

        def owner_count(mask):
            return int(np.unique(owner[mask & on_block]).size)

        rows.append(dict(
            id=entry["id"],
            visible_blocks=len({block["id"] for block in visible.values()}),
            sampled_blocks=owner_count(on_block),
            any_foreground_vote=owner_count(positive),
            any_correct_id_vote=owner_count(positive & (ids == target_ids)),
            any_exact_xyz_vote=owner_count(positive & exact),
            any_exact_xyz_and_id_vote=owner_count(positive & exact & (ids == target_ids)),
            foreground_samples=int(positive.sum()),
            foreground_on_reference_background=int((positive & ~on_block).sum()),
            true_foreground_samples=int(on_block.sum()),
            exact_xyz_on_foreground=int((on_block & positive & exact).sum()),
        ))
    return dict(checkpoint=digest(checkpoint), manifest=digest(snapshot),
                origin="reference minimum visible coordinate on each axis",
                torch=str(torch.__version__), frames=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "snapshot", "checkpoint", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    result = analyze(args.root, args.snapshot, args.checkpoint)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as file:
        json.dump(result, file, indent=2)
        file.write("\n")


if __name__ == "__main__":
    main()
