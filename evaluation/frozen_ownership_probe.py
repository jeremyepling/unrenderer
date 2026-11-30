"""Refit only native-reader affinity weights and replay held-out owner grouping."""

import argparse
from collections import Counter
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from evaluation.calibrated_depth_pilot import check_hash, score_build
from evaluation.depth_prior_pilot import fixed_score
from evaluation.depth_prior_vote_spread import decode_collapsed
from evaluation.pilot_fit_source_grouping import (
    buckets, changes, edge_errors, flat_components, grouping_errors, modal_groups, placement_sets,
)
from evaluation.training_report import summarize
from training.dataset import digest, frame
from training.train import owner_edges, ownership_loss
from unrenderer.native import NativeReader, native_rgb


TRAIN_SHA = "a880011e361eae06ca5d7e9eccde9324f4d93820238f4045f57c7089dd906f46"
VALIDATION_SHA = "84340e2333010960571e0a7ed7e9455748eed20b042b78c773e73b19800ac194"
CHECKPOINT_SHA = "e3e23abc2ba47022d7bcdfa7f05712156fdd57aaba77b3c4181104f7c34d04a6"
SEED = 17
LR = .003
QUANTILES = (0.25, 0.50, 0.75)
TRAIN_ARMS = ("bce", "balanced")
BUCKET_NAMES = ("ignored", "same_owner", "same_material_boundary", "other_owner_boundary", "background_boundary")


def edges(field):
    return ((field[:, :-1], field[:, 1:]), (field[:-1, :], field[1:, :]))


def edge_buckets(owners, material):
    """Pad each link plane to the same size as the two affinity output channels."""
    labels = torch.zeros((2, *owners.shape), dtype=torch.long, device=owners.device)
    for target, (left, right), (left_mat, right_mat) in zip(
        (labels[0, :, :-1], labels[1, :-1, :]), edges(owners), edges(material), strict=True,
    ):
        cross = (left > 0) & (right > 0) & (left != right)
        target[(left == right) & (left > 0)] = 1
        target[cross & (left_mat == right_mat)] = 2
        target[cross & (left_mat != right_mat)] = 3
        target[(left > 0) ^ (right > 0)] = 4
    return labels


def loss_weights(labels):
    memberships = labels[:, None] == torch.arange(1, 5, device=labels.device)[None, :, None, None]
    counts = memberships.sum((2, 3))
    visible = labels > 0
    bce = visible / counts.sum(1).clamp_min(1)[:, None, None]
    weights = (1 / counts.clamp_min(1)) / (counts > 0).sum(1).clamp_min(1)[:, None]
    balanced = (memberships * weights[:, :, None, None]).sum(1)
    live = (counts.sum(1) > 0).sum().clamp_min(1)
    return torch.stack((bce / live, balanced / live)), counts


def weighted_bce(logits, labels, weights):
    return (F.binary_cross_entropy_with_logits(logits, labels, reduction="none") * weights).sum()


class FrozenReader:
    def __init__(self, saved, device):
        self.materials = saved["materials"]
        self.axes = saved["coordinate_sizes"]
        self.model = NativeReader(len(self.materials), self.axes).to(device).eval().requires_grad_(False)
        self.model.load_state_dict(saved["weights"])
        self.layer = self.model.head[-1]
        self.layer.register_forward_pre_hook(self.capture_features)
        self.device = device

    def capture_features(self, module, inputs):
        self.features, = inputs

    @torch.no_grad()
    def read(self, rgb):
        logits, xyz, affinity = self.model(native_rgb(rgb)[None].to(self.device))
        return self.features, logits[0], xyz[0], affinity[0]

    def head(self):
        new = nn.Conv2d(self.layer.in_channels, 2, 1, device=self.device)
        with torch.no_grad():
            new.weight.copy_(self.layer.weight[-2:])
            new.bias.copy_(self.layer.bias[-2:])
        return new


def masks(ids):
    foreground = ids > 0
    return tuple(left & right for left, right in edges(foreground))


def material_map(owners, visible):
    lookup = {block["id"]: block["block_id"] for block in visible.values()}
    vocabulary = {name: index + 1 for index, name in enumerate(sorted(set(lookup.values())))}
    codes = torch.zeros(int(owners.max()) + 1, dtype=torch.long)
    for owner in owners.unique().tolist():
        if owner:
            codes[owner] = vocabulary[lookup[owner]]
    return codes[owners]


def training_samples(args, entries, reader, size):
    samples = []
    count_rows = []
    for entry in entries:
        rgb, face_ids, visible = frame(args.root, entry, "train")
        features, logits, _, _ = reader.read(rgb)
        owners = owner_edges(face_ids, visible, size)
        labels = edge_buckets(owners, material_map(owners, visible)).to(args.device)
        weights, counts = loss_weights(labels)
        samples.append((features, (labels == 1).float(), weights, masks(logits.argmax(0))))
        count_rows.append(counts)
    return samples, torch.stack(count_rows).sum((0, 1)).cpu().tolist()


def fit(args, entries, saved):
    start = perf_counter()
    reader = FrozenReader(saved, args.device)
    samples, counts = training_samples(args, entries, reader, tuple(saved["size"]))
    heads = {name: reader.head() for name in TRAIN_ARMS}
    optimizer = {name: torch.optim.Adam(head.parameters(), lr=LR) for name, head in heads.items()}
    curves = {name: [] for name in TRAIN_ARMS}
    order = torch.Generator().manual_seed(SEED)
    for epoch in range(1, args.epochs + 1):
        totals = torch.zeros(len(heads), device=args.device)
        for index in torch.randperm(len(samples), generator=order).tolist():
            features, labels, weights, _ = samples[index]
            for arm_index, (name, head) in enumerate(heads.items()):
                loss = weighted_bce(head(features)[0], labels, weights[arm_index])
                optimizer[name].zero_grad()
                loss.backward()
                optimizer[name].step()
                totals[arm_index] += loss.detach()
        values = (totals / len(samples)).tolist()
        for name, value in zip(heads, values, strict=True):
            curves[name].append(value)
        if epoch in (1, args.epochs) or epoch % 10 == 0:
            print(f"Ownership readouts {epoch}/{args.epochs}: BCE {values[0]:.5f}; balanced {values[1]:.5f}", flush=True)
    thresholds = calibration(heads, samples)
    if args.device == "cuda":
        torch.cuda.synchronize()
    return ({name: head.cpu().eval().requires_grad_(False) for name, head in heads.items()}, curves,
            dict(zip(BUCKET_NAMES[1:], counts, strict=True)), thresholds, perf_counter() - start)


@torch.no_grad()
def calibration(heads, samples):
    thresholds = {}
    for name, head in heads.items():
        values = []
        for features, _, _, (horizontal, vertical) in samples:
            logits = head(features)[0]
            values.extend((logits[0, :, :-1][horizontal], logits[1, :-1, :][vertical]))
        pooled = torch.cat(values)
        thresholds[name] = {f"q{int(q * 100)}": float(torch.quantile(pooled, q)) for q in QUANTILES}
    return thresholds


def link_acceptance(ids, logits):
    horizontal, vertical = masks(ids)
    return dict(eligible=int(horizontal.sum() + vertical.sum()),
                accepted=int(((logits[0, :, :-1] >= 0) & horizontal).sum()
                             + ((logits[1, :-1, :] >= 0) & vertical).sum()))


def rollup(frames, policies):
    result = {}
    for policy in policies:
        rows = [row["arms"][policy] for row in frames]
        group_counts = Counter()
        edge_counts = Counter()
        delta_counts = Counter()
        for row in rows:
            group_counts.update(row.get("grouping", {}))
            edge_counts.update(row.get("edges", {}))
            for category, changes in row["versus_independent"].items():
                delta_counts.update({f"{category}_{change}": count for change, count in changes.items()})
        result[policy] = dict(ordinary=summarize([row["ordinary"] for row in rows]),
                              training_origin=summarize([row["training_origin"] for row in rows]),
                              grouping=dict(group_counts), edges=dict(edge_counts), versus_independent=dict(delta_counts))
    return result


def decode_source(reader, heads, thresholds, source):
    features, logits, position, affinity = reader.read(source)
    confidence, ids = (value.numpy() for value in logits.softmax(0).max(0))
    xyz = torch.stack([axis.argmax(0) for axis in position.split(reader.axes)], dim=-1).numpy()
    point = xyz.reshape(-1, 3)
    foreground = np.flatnonzero(ids)
    groups = {"voxel_pool": buckets(foreground, map(tuple, point[foreground].tolist()))}
    graphs = {"archived_affinity": affinity.numpy()}
    for name, head in heads.items():
        learned = head(features)[0].numpy()
        graphs[f"{name}_zero"] = learned
        for quantile, threshold in thresholds[name].items():
            graphs[f"{name}_{quantile}"] = learned - threshold
    for name, logits in graphs.items():
        groups[name] = flat_components(ids, xyz, logits)
    choices = {"independent": ids.ravel() > 0}
    for name, components in groups.items():
        choices[name] = modal_groups(components, point, ids.ravel(), confidence.ravel())
    builds = {name: decode_collapsed(point, mask, ids, confidence, reader.materials) for name, mask in choices.items()}
    return ids, confidence, point, graphs, groups, choices, builds


@torch.no_grad()
def evaluate(args, entries, heads, thresholds, saved, archive):
    reader = FrozenReader(saved, "cpu")
    frames = []
    for entry in entries:
        name = entry["id"]
        source = args.root / "frames" / name / "rgb.png"
        ids, confidence, point, graphs, groups, choices, builds = decode_source(reader, heads, thresholds, source)

        # Both learned readouts and all source builds are frozen before labels open.
        _, owners, visible = frame(args.root, entry, "validation")
        truth = {tuple(block["xyz_world"]): block["block_id"] for block in visible.values()}
        registration = np.asarray(list(truth)).min(0).tolist()
        known = owner_edges(owners, visible, tuple(saved["size"])).numpy().ravel()
        owner_material = {block["id"]: block["block_id"] for block in visible.values()}
        labeled = np.flatnonzero(choices["independent"] & (known > 0))
        groups["reference_owner"] = buckets(labeled, known[labeled])
        choices["reference_owner"] = modal_groups(groups["reference_owner"], point, ids.ravel(), confidence.ravel())
        builds["reference_owner"] = decode_collapsed(point, choices["reference_owner"], ids, confidence, reader.materials)

        arms = {}
        control_sets = placement_sets(builds["independent"], owners, visible, truth, registration)
        for method, build in builds.items():
            ordinary = score_build(entry, build, owners, visible)
            ordinary["registration"] = list(ordinary["registration"])
            if method == "independent" and ordinary != archive[name]:
                raise ValueError(f"Frozen independent checkpoint score diverges on {name}")
            fixed = fixed_score(entry, build, owners, visible, truth, registration)
            for score in (ordinary, fixed):
                score.pop("id")
                score.pop("family")
            selected = placement_sets(build, owners, visible, truth, registration)
            arms[method] = dict(ordinary=ordinary, training_origin=fixed,
                                versus_independent=changes(control_sets, selected))
            if method in groups:
                arms[method]["grouping"] = grouping_errors(groups[method], known, choices[method], owner_material)
            if method in graphs:
                arms[method]["edges"] = {**edge_errors(ids, graphs[method], known, owner_material),
                                         **link_acceptance(ids, graphs[method])}
        if arms["independent"]["versus_independent"]["positions"] != arms["voxel_pool"]["versus_independent"]["positions"]:
            raise ValueError(f"Voxel pool did not preserve supported coordinates for {name}")
        frames.append(dict(**entry, rgb_sha256=digest(source), arms=arms))
        detail = " / ".join(str(arms[arm]["ordinary"]["own_id"]) for arm in ("independent", "bce_zero", "balanced_zero"))
        print(f"Score {name}: {detail} photographed owner and ID (independent / BCE / balanced)", flush=True)
    return frames


def run(args):
    start = perf_counter()
    torch.manual_seed(SEED)
    torch.set_num_threads(1)
    hashes = {name: check_hash(getattr(args, name), expected) for name, expected in (
        ("train", TRAIN_SHA), ("validation", VALIDATION_SHA), ("checkpoint", CHECKPOINT_SHA))}
    train = json.loads(args.train.read_text())["frames"]
    validation = json.loads(args.validation.read_text())["frames"]
    if (len(train), len(validation)) != (64, 16) or {e["family"] for e in train} & {e["family"] for e in validation}:
        raise ValueError("Expected the frozen family-disjoint 64/16 split")
    saved = torch.load(args.checkpoint, weights_only=True, map_location="cpu")
    if (saved["version"], saved["seed"], saved["epochs"], saved["snapshot"]) != (3, SEED, 40, TRAIN_SHA):
        raise ValueError("Expected the frozen epoch 40 model")
    archive = json.loads(args.archive.read_text(encoding="utf-8"))
    if (archive["snapshot"], archive["decoder"], archive["split"]) != (VALIDATION_SHA, "independent", "validation"):
        raise ValueError("Expected archived independent validation scores")
    archive_scores = next(row["frames"] for row in archive["checkpoints"] if row["sha256"] == CHECKPOINT_SHA)
    heads, curves, counts, thresholds, fit_seconds = fit(args, train, saved)
    weights = args.out.with_suffix(".heads.pt")
    torch.save({"heads": {name: head.state_dict() for name, head in heads.items()}, "base": CHECKPOINT_SHA}, weights)
    frames = evaluate(args, validation, heads, thresholds, saved, {row["id"]: row for row in archive_scores})
    policies = frames[0]["arms"].keys()
    return dict(
        scope="Refit only the two original 1x1 affinity filters from their archived initialization. The 32 feature "
              "channels, material logits and integer-coordinate logits come from one frozen native reader.",
        objectives={"bce": "Original visible edge BCE, averaged equally over directions.",
                    "balanced": "Equal per-direction BCE weight to each present link category: same-owner, "
                                "same-material different owner, other different owner, and foreground/background."},
        decoder="Same joint XYZ/material plurality and confidence collision rule as the frozen grouping comparison. "
                "Each affinity graph uses connected components at the designated cutoff without an XYZ edge gate.",
        cutoffs="Zero, and each refit's 25th/50th/75th logit percentile over predicted-foreground pairs from fitting "
                "RGB only. Evaluate every predeclared threshold without selecting one on validation.",
        hashes={**hashes, "archive": digest(args.archive), "readouts": digest(weights), "evaluator": digest(Path(__file__))},
        device=args.device, torch_version=torch.__version__, seed=SEED, epochs=args.epochs, steps_per_arm=args.epochs * 64,
        learning_rate=LR, fit_seconds=fit_seconds, elapsed_seconds=perf_counter() - start,
        thresholds=thresholds, training_edges=counts, training_loss=curves, frames=frames,
        arms=rollup(frames, policies), families={family: rollup([row for row in frames if row["family"] == family], policies)
                                                for family in sorted({row["family"] for row in frames})},
    )


def self_test():
    owner = torch.tensor([[1, 1, 2], [3, 1, 0]])
    material = torch.tensor([[1, 1, 1], [2, 1, 0]])
    buckets_test = edge_buckets(owner, material)
    weights, counts = loss_weights(buckets_test)
    assert counts.sum(0).tolist() == [2, 1, 2, 2]
    torch.testing.assert_close(weights.sum((1, 2, 3)), torch.ones(2))
    logits = torch.arange(12).float().reshape(2, 2, 3) / 4 - 1.5
    torch.testing.assert_close(weighted_bce(logits, (buckets_test == 1).float(), weights[0]),
                               ownership_loss(logits[None], owner))
    for axis in range(2):
        totals = [weights[1, axis][buckets_test[axis] == key].sum().item() for key in range(1, 5) if counts[axis, key - 1]]
        assert max(totals) - min(totals) < 1e-7


def main():
    if sys.argv[1:] == ["--self-test"]:
        self_test()
        print("Edge buckets, balanced weights, and original BCE parity passed")
        return
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "checkpoint", "archive", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--train", type=Path, default=Path("datasets/pilot-01/train.json"))
    parser.add_argument("--validation", type=Path, default=Path("datasets/pilot-01/validation.json"))
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    if args.epochs < 1 or args.out.exists() or args.out.with_suffix(".heads.pt").exists():
        parser.error("Use positive epochs and a fresh private output path")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    result = run(args)
    with args.out.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
