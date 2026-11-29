"""Compare frozen material scores with reference grouping of photographed faces."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np
import torch

from evaluation.calibrated_depth_pilot import BASELINE_SHA256, check_hash
from training.dataset import digest, frame
from unrenderer.native import NativeReader, native_rgb


POLICIES = ("best_patch", "best_face", "equal_faces", "pixel_weighted_faces")
PATCH_SIZE = 4
SAMPLE_INDEX = 2
MIN_FACE_PATCHES = 4


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def material_results(sampled_faces, visible, scores, catalog):
    mask = sampled_faces > 0
    face_ids, inverse, counts = np.unique(sampled_faces[mask], return_inverse=True, return_counts=True)
    image_scores = scores[mask]
    ordering = np.argsort(inverse, kind="stable")
    groups = np.split(ordering, np.cumsum(counts[:-1])) if len(counts) else []
    by_owner = defaultdict(list)
    for face_id, indices in zip(face_ids, groups, strict=True):
        if len(indices) < MIN_FACE_PATCHES:
            continue
        patches = image_scores[indices]
        pooled = patches.mean(axis=0)
        strongest = int(patches.max(axis=1).argmax())
        block = visible[int(face_id)]
        by_owner[block["id"]].append((block, pooled, patches[strongest], len(indices)))

    outcomes = defaultdict(Counter)
    for edges in by_owner.values():
        block = edges[0][0]
        pools = np.stack([edge[1] for edge in edges])
        patch_winners = np.stack([edge[2] for edge in edges])
        picks = {
            "best_patch": patch_winners[patch_winners.max(axis=1).argmax()],
            "best_face": pools[pools.max(axis=1).argmax()],
            "equal_faces": pools.mean(axis=0),
            "pixel_weighted_faces": np.average(pools, axis=0, weights=[edge[3] for edge in edges]),
        }
        material = block["block_id"]
        populations = ["all"]
        if block["geometry_kind"] == "full_cube":
            populations.append("full_cube_single_face" if len(edges) == 1 else "full_cube_multiple_faces")
        for population in populations:
            row = outcomes[population]
            row["owners"] += 1
            row["in_catalog"] += material in catalog
            for policy, values in picks.items():
                row[policy + "_correct"] += catalog[int(values.argmax())] == material
            row["best_face_vs_equal_disagree"] += int(picks["best_face"].argmax() != picks["equal_faces"].argmax())
    return outcomes


@torch.inference_mode()
def analyze(root, snapshot, checkpoint):
    manifest = read(snapshot)
    split = manifest["producer_split"]
    if split not in ("train", "validation"):
        raise ValueError("Use a producer train or validation cohort")
    check_hash(checkpoint, BASELINE_SHA256)
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    catalog = saved["materials"]
    torch.set_num_threads(1)
    model = NativeReader(len(catalog)).eval()
    model.load_state_dict(saved["weights"])
    frames = []
    totals = defaultdict(Counter)
    for entry in manifest["frames"]:
        rgb, owners, visible = frame(root, entry, split)
        logits, _, _ = model(native_rgb(rgb)[None])
        # Keep the background class in the probability normalization. It cannot supply a block ID.
        scores = logits[0].softmax(0)[1:].permute(1, 2, 0).numpy()
        sampled = owners[SAMPLE_INDEX::PATCH_SIZE, SAMPLE_INDEX::PATCH_SIZE]
        outcomes = material_results(sampled, visible, scores, catalog)
        frames.append(dict(id=entry["id"], family=entry["family"], populations=outcomes))
        for population, values in outcomes.items():
            totals[population].update(values)
    return dict(snapshot_sha256=digest(snapshot), checkpoint_sha256=BASELINE_SHA256,
                script_sha256=digest(Path(__file__)), min_face_patches=MIN_FACE_PATCHES,
                scope="Reference first-hit face pixels and block ownership supply grouping. "
                      "Only frozen RGB material probabilities supply each prediction. All methods see identical "
                      "owners and faces. These scores isolate recognition, without estimating geometry or grouping.",
                policies=POLICIES, totals=totals, frames=frames)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "snapshot", "checkpoint", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    result = analyze(args.root, args.snapshot, args.checkpoint)
    contents = json.dumps(result, indent=2, allow_nan=False)
    with args.out.open("x", encoding="utf-8") as output:
        output.write(contents + "\n")
    print(json.dumps(result["totals"]))


if __name__ == "__main__":
    main()
