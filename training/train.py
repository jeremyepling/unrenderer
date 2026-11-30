import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

from unrenderer.model import Reader, image_tensor
from unrenderer.native import NativeReader, native_rgb
from .dataset import digest, frame, targets


def owner_edges(owners, visible, size):
    samples = np.asarray(Image.fromarray(owners.astype(np.int32)).resize(
        size, Image.Resampling.NEAREST))
    lookup = np.zeros(int(owners.max()) + 1, dtype=np.int64)
    for fid, block in visible.items():
        lookup[fid] = block["id"]
    return torch.from_numpy(lookup[samples])


def ownership_loss(logits, owners):
    direction_losses = []
    for prediction, left, right in (
        (logits[0, 0, :, :-1], owners[:, :-1], owners[:, 1:]),
        (logits[0, 1, :-1, :], owners[:-1, :], owners[1:, :]),
    ):
        visible = (left > 0) | (right > 0)
        if visible.any():
            direction_losses.append(F.binary_cross_entropy_with_logits(
                prediction[visible], (left[visible] == right[visible]).float()))
    return torch.stack(direction_losses).mean() if direction_losses else logits.sum() * 0


def coordinate_classification_loss(logits, xyz, mask, coordinate_sizes):
    axes = logits[0].split(coordinate_sizes, dim=0)
    targets = xyz[:, mask].long()
    return torch.stack([
        F.cross_entropy(axis[:, mask].T, target)
        for axis, target in zip(axes, targets)
    ]).mean()


def relative_position_loss(positions, xyz, owners):
    errors_by_direction = []
    counts_by_direction = []
    for dim, left, right in (
        (-1, owners[:, :-1], owners[:, 1:]),
        (-2, owners[:-1, :], owners[1:, :]),
    ):
        visible = (left > 0) & (right > 0)
        same_owner = left == right
        buckets = torch.stack((visible & same_owner, visible & ~same_owner))
        error = F.smooth_l1_loss(
            positions[0].diff(dim=dim), xyz.diff(dim=dim), reduction="none").mean(0)
        errors_by_direction.append(error.masked_fill(~buckets, 0).sum(dim=(1, 2)))
        counts_by_direction.append(buckets.sum(dim=(1, 2)))

    # Pool left/right and top/bottom pairs before weighting the two owner buckets equally.
    errors = sum(errors_by_direction)
    counts = sum(counts_by_direction)
    return (errors / counts.clamp_min(1)).sum() / (counts > 0).sum().clamp_min(1)


def append_loss_row(curve, epoch, metrics, totals, sample_count):
    curve.append(dict(epoch=epoch, **{metric: total / sample_count for metric, total in zip(metrics, totals)}))


def flush_losses(curve, pending, metrics, sample_count):
    values = torch.stack([loss for epoch in pending for step in epoch for loss in step])
    epochs = values.reshape(len(pending), sample_count, len(metrics)).cpu().tolist()
    for steps in epochs:
        # Match the original step order and Python float accumulation for each metric.
        totals = [0.0] * len(metrics)
        for losses in steps:
            for index, value in enumerate(losses):
                totals[index] += value
        append_loss_row(curve, len(curve) + 1, metrics, totals, sample_count)
    pending.clear()


def main():
    parser = argparse.ArgumentParser()
    for arg in ("root", "snapshot", "out"):
        parser.add_argument("--" + arg, type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--shuffle-seed", type=int,
                        help="Set sample order independently of model initialization.")
    parser.add_argument("--native-ownership", action="store_true")
    parser.add_argument("--native-coordinate-classification", action="store_true",
                        help="Classify visible relative XYZ coordinates on the native reader.")
    parser.add_argument("--native-relative-loss", action="store_true",
                        help="Supervise adjacent visible coordinate differences on native regression.")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--track", action="store_true",
                        help="Record epoch losses and retain epoch 1 and midpoint weights.")
    parser.add_argument("--save-epoch", type=int, action="append", default=[], metavar="EPOCH",
                        help="Keep an additional checkpoint at this epoch. May be repeated.")
    parser.add_argument("--device-resident", action="store_true",
                        help="Keep all prepared training samples on CUDA for the duration of the fit.")
    parser.add_argument("--loss-report-interval", type=int, default=1, metavar="EPOCHS",
                        help="Batch loss reads and curve writes across this many epochs. Requires --track.")
    args = parser.parse_args()
    if args.epochs < 1 or args.out.exists():
        parser.error("Use positive epochs and a fresh checkpoint path")
    if any(epoch < 1 or epoch > args.epochs for epoch in args.save_epoch):
        parser.error("--save-epoch must be within the fit")
    if args.native_coordinate_classification and not args.native_ownership:
        parser.error("--native-coordinate-classification requires --native-ownership")
    if args.native_relative_loss and (not args.native_ownership or args.native_coordinate_classification):
        parser.error("--native-relative-loss requires --native-ownership with coordinate regression")
    if args.device_resident and args.device != "cuda":
        parser.error("--device-resident requires --device cuda")
    if args.loss_report_interval < 1 or args.loss_report_interval > 1 and not args.track:
        parser.error("Use a positive --loss-report-interval and --track for deferred reporting")
    torch.manual_seed(args.seed)
    torch.set_num_threads(1)
    entries = json.loads(args.snapshot.read_text())["frames"]
    if not entries or len({e["id"] for e in entries}) != len(entries):
        raise ValueError("Expected distinct training frames")
    names = set()
    for entry in entries:
        _, _, visible = frame(args.root, entry, "train")
        names.update(b["block_id"] for b in visible.values())
    materials = sorted(names)
    vocab = {name: index + 1 for index, name in enumerate(materials)}
    size = (360, 225) if args.native_ownership else (96, 60)
    version = 2 if args.native_ownership else 1
    # Prepare the frozen samples once for the fit.
    samples = []
    for entry in entries:
        rgb, owners, visible = frame(args.root, entry, "train")
        classes, xyz = targets(owners, visible, size, vocab)
        image = native_rgb(rgb) if args.native_ownership else image_tensor(rgb, size)
        if args.native_ownership and image.shape[-2:] != (size[1]*4, size[0]*4):
            raise ValueError("Expected a 1440 × 900 native capture")
        affinity = owner_edges(owners, visible, size) if args.native_ownership else torch.empty(0)
        samples.append((image[None], torch.from_numpy(classes), torch.from_numpy(xyz), affinity))
    coordinate_sizes = None
    if args.native_coordinate_classification:
        # Coordinates are nonnegative and zero at all unsupervised patches.
        maxima = torch.stack([xyz.flatten(1).amax(1) for _, _, xyz, _ in samples]).amax(0)
        coordinate_sizes = (maxima.long() + 1).tolist()
        version = 3
    if args.device_resident:
        samples = [tuple(t.to(args.device) for t in sample) for sample in samples]
    model = (NativeReader(len(materials), coordinate_sizes) if args.native_ownership
             else Reader(len(materials))).to(args.device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.003)
    geometry_metric = "visible_xyz_smooth_l1" if coordinate_sizes is None else "visible_xyz_ce"
    metrics = ["material_background_ce", geometry_metric]
    if args.native_ownership:
        metrics.append("owner_affinity_bce")
    if args.native_relative_loss:
        metrics.append("visible_relative_xyz_smooth_l1")
    shuffle = (None if args.shuffle_seed is None
               else torch.Generator().manual_seed(args.shuffle_seed))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    curve = []
    deferred = args.loss_report_interval > 1
    pending = []
    checkpoint_epochs = {*args.save_epoch, args.epochs}
    if args.track:
        checkpoint_epochs.update((1, args.epochs // 2))
    for epoch in range(1, args.epochs + 1):
        totals = [0.0] * len(metrics)
        epoch_losses = []
        for index in torch.randperm(len(samples), generator=shuffle).tolist():
            sample = samples[index]
            if not args.device_resident:
                sample = tuple(t.to(args.device) for t in sample)
            image, labels, xyz, owner = sample
            outputs = model(image)
            logits, positions = outputs[:2]
            mask = labels > 0
            appearance = F.cross_entropy(logits, labels[None])
            if not mask.any():
                geometry = positions.sum() * 0
            elif coordinate_sizes is None:
                geometry = F.smooth_l1_loss(positions[0, :, mask], xyz[:, mask])
            else:
                geometry = coordinate_classification_loss(positions, xyz, mask, coordinate_sizes)
            loss = appearance + geometry
            if deferred:
                losses = [appearance.detach(), geometry.detach()]
            if args.native_ownership:
                affinity = ownership_loss(outputs[2], owner)
                loss = loss + affinity
                if deferred:
                    losses.append(affinity.detach())
                else:
                    totals[2] += float(affinity.detach())
            if args.native_relative_loss:
                relative = relative_position_loss(positions, xyz, owner)
                loss = loss + relative
                if deferred:
                    losses.append(relative.detach())
                else:
                    totals[3] += float(relative.detach())
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            if deferred:
                epoch_losses.append(losses)
            else:
                totals[0] += float(appearance.detach())
                totals[1] += float(geometry.detach())
        save_checkpoint = epoch in checkpoint_epochs
        report_losses = not deferred or save_checkpoint or epoch % args.loss_report_interval == 0
        if deferred:
            pending.append(epoch_losses)
            if report_losses:
                flush_losses(curve, pending, metrics, len(samples))
        else:
            append_loss_row(curve, epoch, metrics, totals, len(samples))
        if save_checkpoint:
            path = args.out if epoch == args.epochs else args.out.with_suffix(f".epoch-{epoch}.pt")
            checkpoint = dict(version=version, weights=model.state_dict(), size=list(size),
                              materials=materials, snapshot=digest(args.snapshot),
                              epochs=epoch, seed=args.seed)
            if coordinate_sizes is not None:
                checkpoint["coordinate_sizes"] = coordinate_sizes
            if args.shuffle_seed is not None:
                checkpoint["shuffle_seed"] = args.shuffle_seed
            if args.native_relative_loss:
                checkpoint["native_relative_loss"] = True
            torch.save(checkpoint, path)
        if args.track and report_losses:
            args.out.with_suffix(".curve.json").write_text(json.dumps(curve, indent=2))


if __name__ == "__main__":
    main()
