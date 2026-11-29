"""Measure available photographed-block votes using reference owner and origin labels."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
import torch

from training.dataset import digest, frame, targets
from training.train import owner_edges
from unrenderer.native import NativeReader, native_rgb


@torch.inference_mode()
def analyze(root, snapshot, checkpoint, split):
    torch.set_num_threads(1)
    saved = torch.load(checkpoint, weights_only=True, map_location="cpu")
    if saved["version"] not in (2, 3):
        raise ValueError("Expected the native reader checkpoint")
    sizes = saved.get("coordinate_sizes")
    model = NativeReader(len(saved["materials"]), sizes)
    model.load_state_dict(saved["weights"])
    model.eval()
    vocabulary = defaultdict(lambda: -1, {name: i + 1 for i, name in enumerate(saved["materials"])})
    rows = []
    for entry in json.loads(snapshot.read_text())["frames"]:
        rgb, owners, visible = frame(root, entry, split)
        size = tuple(saved["size"])
        target_ids, target_xyz = targets(owners, visible, size, vocabulary)
        owner = owner_edges(owners, visible, size).numpy()
        logits, xyz, _ = model(native_rgb(rgb)[None])
        if sizes is not None:
            xyz = torch.stack([axis.argmax(1) for axis in xyz.split(sizes, dim=1)], dim=1)
        ids = logits[0].argmax(0).numpy()
        exact_axes = xyz[0].round().numpy() == target_xyz
        exact = exact_axes.all(axis=0)
        positive = ids > 0
        on_block = owner > 0
        selected = on_block & positive

        # Diagnostic only: aggregate the model's material beliefs by true owner.
        # Placement and ownership are supplied by the reference for this count.
        sampled_owners, first, inverse = np.unique(
            owner[selected], return_index=True, return_inverse=True)
        probabilities = logits[0].softmax(dim=0)[1:, selected].T.numpy()
        totals = np.zeros((sampled_owners.size, len(saved["materials"])), dtype=np.float64)
        np.add.at(totals, inverse, probabilities)
        oracle_materials = totals.argmax(axis=1) + 1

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
            correct_id_with_reference_owner=(
                int((oracle_materials == target_ids[selected][first]).sum())),
            foreground_samples=int(positive.sum()),
            foreground_on_reference_background=int((positive & ~on_block).sum()),
            true_foreground_samples=int(on_block.sum()),
            exact_xyz_on_foreground=int((on_block & positive & exact).sum()),
            exact_axis_on_foreground={
                axis: int((on_block & positive & matches).sum())
                for axis, matches in zip(("x", "y", "z"), exact_axes)
            },
        ))
    return dict(checkpoint=digest(checkpoint), manifest=digest(snapshot),
                origin="reference minimum visible coordinate on each axis", split=split,
                torch=str(torch.__version__), frames=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "snapshot", "checkpoint", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--split", choices=("train", "validation"), default="train")
    args = parser.parse_args()
    result = analyze(args.root, args.snapshot, args.checkpoint, args.split)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as file:
        json.dump(result, file, indent=2)
        file.write("\n")


if __name__ == "__main__":
    main()
