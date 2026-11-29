"""Replay the frozen four-frame grouping pilot and inspect its components."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np
import torch

from evaluation.score import score
from evaluation.training_report import summarize, trace
from training.dataset import digest, frame
from training.train import owner_edges
from unrenderer.group_votes import component_winners, place_winners, vote_components
from unrenderer.native import NativeReader, native_rgb


SNAPSHOT_SHA256 = "b6c0890d7b046bba166c80f9e0e27b2583d6c867ffd619695adae217fda8aec7"
CHECKPOINT_SHA256 = "03b17abe82dbe2dbc6b4050cf26f5222b9913acc59e4aca64872cdbc098073f0"


def oracle_affinity(owners):
    """Join adjacent samples of one known block, including links across its faces."""
    affinity = np.full((2, *owners.shape), -1, dtype=np.int8)
    affinity[0, :, :-1] = 2 * ((owners[:, :-1] > 0) & (owners[:, :-1] == owners[:, 1:])) - 1
    affinity[1, :-1, :] = 2 * ((owners[:-1, :] > 0) & (owners[:-1, :] == owners[1:, :])) - 1
    return affinity


def inspect_groups(components, winners, owners, visible):
    size_counts = Counter()
    owner_counts = Counter()
    owner_sets_by_point = defaultdict(set)
    materials_by_point = defaultdict(set)
    proposals_by_point = Counter()
    represented = set()
    represented_in_pure_components = set()
    mixed_samples = 0
    samples_off_visible_owners = 0
    dominant_owner_samples = 0
    pure_components_with_background = 0
    correct_native_owner = 0
    correct_native_owner_and_id = 0
    truth = {b["id"]: b for b in visible.values()}
    origin = np.min([b["xyz_world"] for b in visible.values()], axis=0)
    largest = []
    for pixels, (_, block) in zip(components, winners, strict=True):
        size = len(pixels)
        counts = Counter(int(owners[y, x]) for y, x in pixels)
        background = counts.pop(0, 0)
        owner_count = len(counts)
        point = tuple(block["xyz"])
        proposals_by_point[point] += 1
        owner_sets_by_point[point].update(counts)
        materials_by_point[point].add(block["block_id"])
        size_counts[size] += 1
        owner_counts[owner_count] += 1
        samples_off_visible_owners += background
        dominant_owner_samples += max(counts.values(), default=0)
        represented.update(counts)
        if owner_count > 1:
            mixed_samples += size
        if owner_count == 1:
            if background:
                pure_components_with_background += 1
            else:
                represented_in_pure_components.update(counts)
        x, y = block["evidence_xy"]
        evidence_owner = truth.get(owners[y, x])
        if evidence_owner and tuple(evidence_owner["xyz_world"] - origin) == point:
            correct_native_owner += 1
            correct_native_owner_and_id += evidence_owner["block_id"] == block["block_id"]
        largest.append(dict(samples=size, visible_owners=owner_count, background_samples=background,
                            dominant_owner_samples=max(counts.values(), default=0)))

    collisions = {point: count for point, count in proposals_by_point.items() if count > 1}
    return dict(
        foreground_samples=sum(size * count for size, count in size_counts.items()),
        component_count=len(components),
        component_size_histogram=dict(sorted(size_counts.items())),
        visible_owners_per_component_histogram=dict(sorted(owner_counts.items())),
        largest_components=sorted(largest, key=lambda group: group["samples"], reverse=True)[:5],
        distinct_visible_owners=len(truth),
        visible_owners_in_foreground_components=len(represented),
        visible_owners_in_pure_components=len(represented_in_pure_components),
        components_with_one_owner_and_background=pure_components_with_background,
        samples_in_mixed_owner_components=mixed_samples,
        samples_off_visible_owners=samples_off_visible_owners,
        dominant_visible_owner_samples=dominant_owner_samples,
        proposed_xyz_count=len(proposals_by_point),
        colliding_xyz_count=len(collisions),
        proposals_dropped_by_xyz_collision=sum(count - 1 for count in collisions.values()),
        colliding_xyz_with_multiple_visible_owners=sum(len(owner_sets_by_point[p]) > 1 for p in collisions),
        colliding_xyz_with_multiple_materials=sum(len(materials_by_point[p]) > 1 for p in collisions),
        proposal_count_per_xyz_histogram=dict(sorted(Counter(proposals_by_point.values()).items())),
        pre_collision_proposals_at_evidence_owner_native_xyz=correct_native_owner,
        pre_collision_proposals_at_evidence_owner_native_xyz_and_id=correct_native_owner_and_id,
    )


@torch.inference_mode()
def replay(root, entries, saved):
    model = NativeReader(len(saved["materials"]))
    model.load_state_dict(saved["weights"])
    model.eval()
    results = {arm: [] for arm in ("affinity", "affinity-xyz", "oracle-owner")}
    size = saved["size"]
    for entry in entries:
        rgb, owners, visible = frame(root, entry, "train")
        image = native_rgb(rgb)
        if image.shape[-2:] != (size[1] * 4, size[0] * 4):
            raise ValueError("Native pilot checkpoint requires its original image dimensions")
        logits, positions, affinity = model(image[None])
        confidence, ids = (part.numpy() for part in logits[0].softmax(0).max(0))
        xyz = positions[0].permute(1, 2, 0).numpy()
        sampled_owners = owner_edges(owners, visible, tuple(size)).numpy()
        truth_materials = {tuple(b["xyz_world"]): b["block_id"] for b in visible.values()}
        for arm, edges, gate in (
            ("affinity", affinity[0].numpy(), False),
            ("affinity-xyz", affinity[0].numpy(), True),
            ("oracle-owner", oracle_affinity(sampled_owners), False),
        ):
            components = vote_components(ids, xyz, edges, limit_position_step=gate)
            winners = list(component_winners(components, ids, confidence, xyz, saved["materials"]))
            build = dict(version=1, evidence_size=size, blocks=place_winners(winners))
            result = score(build, visible)
            traced = trace(build, owners, visible, result["registration"])
            group_metrics = inspect_groups(components, winners, sampled_owners, visible)
            results[arm].append(dict(
                id=entry["id"], family=entry["family"], frame_sha256=entry["frame_sha256"],
                **result, own=sum(own for own, _ in traced.values()),
                own_id=sum(own and material == truth_materials.get(p)
                           for p, (own, material) in traced.items()),
                grouping=group_metrics,
            ))
    return {arm: dict(**summarize(rows), frames=rows) for arm, rows in results.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("root", "snapshot", "checkpoint", "out"):
        parser.add_argument("--" + arg, type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Use a fresh output path")
    if digest(args.snapshot) != SNAPSHOT_SHA256 or digest(args.checkpoint) != CHECKPOINT_SHA256:
        parser.error("Expected the frozen four-frame training manifest and native epoch-200 checkpoint")
    torch.set_num_threads(1)
    saved = torch.load(args.checkpoint, weights_only=True, map_location="cpu")
    entries = json.loads(args.snapshot.read_text())["frames"]
    source_dir = Path(__file__).resolve().parents[1]
    sources = ("evaluation/grouping_diagnostic.py", "evaluation/score.py", "evaluation/training_report.py",
               "src/unrenderer/group_votes.py", "src/unrenderer/native.py", "training/dataset.py", "training/train.py")
    receipt = dict(
        snapshot_sha256=SNAPSHOT_SHA256, checkpoint_sha256=CHECKPOINT_SHA256,
        split="train", epochs=saved["epochs"], seed=saved["seed"], evidence_size=saved["size"],
        torch=str(torch.__version__), numpy=np.__version__,
        source_sha256={source: digest(source_dir / source) for source in sources},
        oracle="Connected true same-owner neighbors among the same predicted foreground. "
               "Predicted foreground outside a known owner stays singleton. No position gate.",
        arms=replay(args.root, entries, saved),
    )
    with args.out.open("x", encoding="utf-8") as output:
        json.dump(receipt, output, indent=2)
        output.write("\n")


if __name__ == "__main__":
    main()
