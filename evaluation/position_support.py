"""Replay the frozen native pilot with minimum support per rounded position."""
import argparse
from collections import Counter
import json
from pathlib import Path

import torch

from evaluation.score import score
from evaluation.training_report import summarize, trace
from training.dataset import digest, frame
from unrenderer.native import NativeReader, native_rgb


SNAPSHOT_SHA256 = "b6c0890d7b046bba166c80f9e0e27b2583d6c867ffd619695adae217fda8aec7"
CHECKPOINT_SHA256 = "03b17abe82dbe2dbc6b4050cf26f5222b9913acc59e4aca64872cdbc098073f0"
MINIMUM_VOTES = {
    "independent": 1,
    "min-support-2": 2,
    "min-support-4": 4,
    "min-support-8": 8,
}


def builds_from_votes(logits, xyz, materials, evidence_size):
    confidence, ids = logits.softmax(0).max(0)
    rounded = xyz.round().int().permute(1, 2, 0).tolist()
    classes = ids.tolist()
    scores = confidence.tolist()
    counts = Counter()
    strongest = {}
    # Match the independent decoder's rounding, visit order and strict tie rule.
    for y, x in (ids > 0).nonzero().tolist():
        point = tuple(rounded[y][x])
        counts[point] += 1
        material_score = scores[y][x]
        if point not in strongest or material_score > strongest[point]["material_score"]:
            strongest[point] = dict(xyz=point, block_id=materials[classes[y][x] - 1],
                                    evidence_xy=[x, y], material_score=material_score)
    return {
        arm: dict(version=1, evidence_size=evidence_size,
                  blocks=[block for point, block in strongest.items() if counts[point] >= minimum])
        for arm, minimum in MINIMUM_VOTES.items()
    }


@torch.inference_mode()
def predict_arms(rgb_path, model, materials, evidence_size):
    rgb = native_rgb(rgb_path)
    if (rgb.shape[-1], rgb.shape[-2]) != tuple(4 * n for n in evidence_size):
        raise ValueError("Native pilot checkpoint requires its original image dimensions")
    logits, xyz, _ = model(rgb[None])
    return builds_from_votes(logits[0], xyz[0], materials, evidence_size)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("root", "snapshot", "checkpoint", "out"):
        parser.add_argument("--" + arg, type=Path, required=True)
    args = parser.parse_args()
    if digest(args.snapshot) != SNAPSHOT_SHA256 or digest(args.checkpoint) != CHECKPOINT_SHA256:
        raise ValueError("This replay requires the frozen tiny-train snapshot and native epoch-200 checkpoint")

    torch.set_num_threads(1)
    saved = torch.load(args.checkpoint, weights_only=True, map_location="cpu")
    materials, evidence_size = saved["materials"], saved["size"]
    model = NativeReader(len(materials)).eval()
    model.load_state_dict(saved["weights"])
    args.out.mkdir(parents=True, exist_ok=False)
    results = {arm: [] for arm in MINIMUM_VOTES}
    frames = json.loads(args.snapshot.read_text())["frames"]
    for entry in frames:
        rgb, owners, visible = frame(args.root, entry, "train")
        builds = predict_arms(rgb, model, materials, evidence_size)
        truth = {tuple(block["xyz_world"]): block["block_id"] for block in visible.values()}
        baseline_registration = score(builds["independent"], visible)["registration"]
        for arm, build in builds.items():
            metrics = score(build, visible)
            traced = trace(build, owners, visible, metrics["registration"])
            fixed = trace(build, owners, visible, baseline_registration)
            results[arm].append(dict(
                id=entry["id"], family=entry["family"], **metrics,
                own=sum(own for own, _ in traced.values()),
                own_id=sum(own and material == truth.get(point)
                           for point, (own, material) in traced.items()),
                fixed_registration_correct=len(fixed.keys() & truth.keys()),
                fixed_registration_own_id=sum(own and material == truth.get(point)
                                              for point, (own, material) in fixed.items()),
            ))

    receipt = dict(
        snapshot=SNAPSHOT_SHA256, split="train", checkpoint=args.checkpoint.name,
        checkpoint_sha256=CHECKPOINT_SHA256, torch=str(torch.__version__),
        runner_sha256=digest(Path(__file__)),
        scorer_sha256=digest(Path(score.__code__.co_filename)),
        ownership_scorer_sha256=digest(Path(trace.__code__.co_filename)),
        arms={arm: dict(minimum_votes=MINIMUM_VOTES[arm], **summarize(rows), frames=rows)
              for arm, rows in results.items()},
    )
    (args.out / "scores.json").write_text(json.dumps(receipt, indent=2) + "\n")


if __name__ == "__main__":
    main()
