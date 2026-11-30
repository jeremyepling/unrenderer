"""Measure one-image native XYZ learnability with and without the auxiliary objectives."""

import argparse
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import torch.nn.functional as F

from training.dataset import digest, frame, targets
from training.train import owner_edges
from unrenderer.native import NativeReader, native_rgb


SNAPSHOT_SHA256 = "b6c0890d7b046bba166c80f9e0e27b2583d6c867ffd619695adae217fda8aec7"
SIZE = (360, 225)
SEED = 17
LR = 0.003
CHECKPOINTS = (200, 800, 2000)


def static_affinity(owner, device):
    directions = []
    for left, right in ((owner[:, :-1], owner[:, 1:]), (owner[:-1, :], owner[1:, :])):
        considered = ((left > 0) | (right > 0)).flatten().nonzero().flatten()
        if len(considered):
            pair_target = (left == right).flatten().index_select(0, considered).float()
            directions.append((considered.to(device), pair_target.to(device)))
        else:
            directions.append(None)
    return directions


def cached_affinity_loss(logits, directions):
    predictions = (logits[0, 0, :, :-1], logits[0, 1, :-1, :])
    losses = [F.binary_cross_entropy_with_logits(prediction.reshape(-1).index_select(0, indices), target)
              for prediction, direction in zip(predictions, directions, strict=True) if direction is not None
              for indices, target in (direction,)]
    return torch.stack(losses).mean() if losses else logits.sum() * 0


def exact_xyz(predicted, expected, materials, owner_ids, truth):
    """Score fixed-origin foreground votes and the first raster vote at each distinct XYZ."""
    rounded = np.rint(predicted).astype(np.int64)
    exact = np.all(rounded == expected, axis=1)
    coords, first = np.unique(rounded, axis=0, return_index=True)
    placed = {tuple(point): int(materials[index]) for point, index in zip(coords, first, strict=True)}
    hits = placed.keys() & truth.keys()
    visible_sampled = len(set(owner_ids.tolist()))
    own = int(exact[first].sum())
    return dict(valid_foreground_votes=len(rounded), raw_exact_xyz_votes=int(exact.sum()),
                raw_exact_xyz_vote_fraction=float(exact.mean()), sampled_visible_owners=visible_sampled,
                raw_owners_with_any_exact_xyz_vote=len(set(owner_ids[exact].tolist())),
                visible_reference_positions=len(truth), decoded_positions=len(placed), correct_xyz=len(hits),
                photographed_owner_hits=own, photographed_owner_exact_id=own,
                coordinate_and_id_hits=sum(placed[point] == truth[point] for point in hits),
                misses=len(truth) - len(hits), extras=len(placed) - len(hits),
                mean_absolute_xyz_error_blocks=float(np.abs(predicted - expected).mean()))


def train_arm(model, sample, diagnostic, device, joint):
    image, labels, indices, target, affinity = sample
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    rows = []
    completed = 0
    for milestone in CHECKPOINTS:
        wall = perf_counter()
        if device.type == "cuda":
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
        for _ in range(milestone - completed):
            logits, xyz, edge_logits = model(image)
            geometry = F.smooth_l1_loss(xyz[0].flatten(1).index_select(1, indices), target)
            loss = geometry
            if joint:
                loss = loss + F.cross_entropy(logits, labels[None]) + cached_affinity_loss(edge_logits, affinity)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        if device.type == "cuda":
            end.record()
            end.synchronize()
            cuda_seconds = start.elapsed_time(end) / 1000
        else:
            cuda_seconds = None
        train_seconds = perf_counter() - wall
        score_started = perf_counter()
        with torch.inference_mode():
            _, xyz, _ = model(image)
            geometry = xyz[0].flatten(1).index_select(1, indices).T.cpu().numpy()
        if not np.isfinite(geometry).all():
            raise ValueError("One-image geometry became nonfinite")
        row = dict(updates=milestone, train_wall_seconds=train_seconds, train_cuda_seconds=cuda_seconds,
                   **exact_xyz(geometry, *diagnostic))
        row["diagnostic_wall_seconds"] = perf_counter() - score_started
        rows.append(row)
        completed = milestone
        print(json.dumps(dict(arm="joint" if joint else "geometry_only", **row)), flush=True)
    return rows


def run(args):
    start = perf_counter()
    if digest(args.snapshot) != SNAPSHOT_SHA256:
        raise ValueError("Use the exact frozen tiny-train snapshot")
    entry = json.loads(args.snapshot.read_text(encoding="utf-8"))["frames"][0]
    rgb, owner_raster, visible = frame(args.root, entry, "train")
    vocabulary = sorted({block["block_id"] for block in visible.values()})
    classes = {label: index + 1 for index, label in enumerate(vocabulary)}
    labels, xyz = targets(owner_raster, visible, SIZE, classes)
    owners = owner_edges(owner_raster, visible, SIZE)
    image = native_rgb(rgb)[None]
    if image.shape[-2:] != (SIZE[1] * 4, SIZE[0] * 4) or not (labels > 0).any():
        raise ValueError("Expected the model's native RGB grid and nonempty visible geometry")
    mask = labels > 0
    if not np.array_equal(mask, owners.numpy() > 0):
        raise ValueError("Native geometry and owner-edge sampling differ")
    origin = np.min([block["xyz_world"] for block in visible.values()], axis=0)
    truth = {tuple(np.asarray(block["xyz_world"]) - origin): classes[block["block_id"]] for block in visible.values()}
    diagnostic = (xyz[:, mask].T, labels[mask], owners.numpy()[mask], truth)
    device = torch.device(args.device)
    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    initial = NativeReader(len(vocabulary))
    init_sha = sha256(b"".join(tensor.detach().numpy().tobytes() for tensor in initial.state_dict().values())).hexdigest()
    indices = torch.from_numpy(np.flatnonzero(mask)).to(device)
    sample = (image.to(device), torch.from_numpy(labels).to(device), indices,
              torch.from_numpy(xyz[:, mask]).to(device), static_affinity(owners, device))
    arms = {}
    for name in ("joint", "geometry_only"):
        model = deepcopy(initial).to(device)
        arms[name] = train_arm(model, sample, diagnostic, device, joint=name == "joint")
        del model
    return dict(scope="Both arms repeatedly train on the same first frozen tiny-train image. This is a memorization "
                "control. Geometry is decoded at the fixed reference training origin with reference foreground and "
                "IDs, equal confidence and raster-first ties. The geometry-only appearance outputs are unused.",
                frame=entry, rgb_sha256=digest(rgb), snapshot_sha256=SNAPSHOT_SHA256, reference_origin=origin.tolist(),
                material_vocabulary=vocabulary, initial_weights_sha256=init_sha, seed=SEED, adam_learning_rate=LR,
                updates=CHECKPOINTS, device=str(device), cuda_device=torch.cuda.get_device_name(device)
                if device.type == "cuda" else None, torch=str(torch.__version__), elapsed_seconds=perf_counter() - start,
                code_sha256={name: digest(Path(fn.__code__.co_filename)) for name, fn in {
                    "evaluator": run, "native_reader": NativeReader.forward, "targets": targets, "ownership_samples": owner_edges}.items()},
                arms=arms)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "snapshot", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Use a fresh report path")
    result = run(args)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2, allow_nan=False)
        handle.write("\n")


if __name__ == "__main__":
    main()
