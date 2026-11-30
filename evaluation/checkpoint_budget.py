"""Compare checkpoint predictions at equal output counts and fixed registration."""

import argparse
import json
from pathlib import Path

import torch

from evaluation.depth_prior_pilot import fixed_score, report_placement
from evaluation.score import score
from training.dataset import digest, frame
from unrenderer.predict import predict


def compare(root, snapshot, checkpoints):
    rows = {checkpoint: {"ordinary_shift": [], "baseline_shift": []}
            for checkpoint in checkpoints}
    for entry in json.loads(snapshot.read_text())["frames"]:
        rgb, owners, visible = frame(root, entry, "validation")
        builds = [predict(rgb, checkpoint) for checkpoint in checkpoints]
        shifts = [score(build, visible)["registration"] for build in builds]
        budget = min(len(build["blocks"]) for build in builds)
        truth = {tuple(block["xyz_world"]): block["block_id"] for block in visible.values()}
        for checkpoint, build, shift in zip(checkpoints, builds, shifts, strict=True):
            ranked = sorted(build["blocks"], key=lambda block: (-block["material_score"], block["xyz"]))
            capped = dict(build, blocks=ranked[:budget])
            rows[checkpoint]["ordinary_shift"].append(
                fixed_score(entry, capped, owners, visible, truth, shift))
            rows[checkpoint]["baseline_shift"].append(
                fixed_score(entry, capped, owners, visible, truth, shifts[0]))
    return {
        "snapshot": digest(snapshot),
        "rule": "Per-frame minimum output count, ranked by material confidence then coordinates.",
        "baseline_shift": checkpoints[0].name,
        "checkpoints": [
            dict(checkpoint=checkpoint.name, sha256=digest(checkpoint),
                 **{mode: report_placement(scores) for mode, scores in modes.items()})
            for checkpoint, modes in rows.items()
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "snapshot", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--checkpoints", type=Path, nargs=2, required=True,
                        metavar=("BASELINE", "CHALLENGER"))
    args = parser.parse_args()
    torch.set_num_threads(1)
    result = compare(args.root, args.snapshot, args.checkpoints)
    with args.out.open("x", encoding="utf-8") as output:
        output.write(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
