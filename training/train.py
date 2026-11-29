import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from unrenderer.model import Reader, image_tensor
from .dataset import digest, frame, targets


def main():
    parser = argparse.ArgumentParser()
    for arg in ("root", "snapshot", "out"):
        parser.add_argument("--" + arg, type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--track", action="store_true",
                        help="Record epoch losses and retain epoch 1 and midpoint weights.")
    args = parser.parse_args()
    if args.epochs < 1 or args.out.exists():
        parser.error("Use positive epochs and a fresh checkpoint path")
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
    size = (96, 60)
    model = Reader(len(materials))
    optimizer = torch.optim.Adam(model.parameters(), lr=0.003)
    # Cache the small, resized tensors for this bounded pilot.
    samples = []
    for entry in entries:
        rgb, owners, visible = frame(args.root, entry, "train")
        classes, xyz = targets(owners, visible, size, vocab)
        samples.append((image_tensor(rgb, size)[None], torch.from_numpy(classes),
                        torch.from_numpy(xyz)))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    curve = []
    for epoch in range(1, args.epochs + 1):
        totals = [0.0, 0.0]
        for index in torch.randperm(len(samples)).tolist():
            image, labels, xyz = samples[index]
            logits, positions = model(image)
            mask = labels > 0
            appearance = F.cross_entropy(logits, labels[None])
            geometry = positions.sum() * 0
            if mask.any():
                geometry = F.smooth_l1_loss(positions[0, :, mask], xyz[:, mask])
            loss = appearance + geometry
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            totals[0] += float(appearance.detach())
            totals[1] += float(geometry.detach())
        curve.append(dict(epoch=epoch, material_background_ce=totals[0]/len(samples),
                          visible_xyz_smooth_l1=totals[1]/len(samples)))
        if epoch == args.epochs or args.track and epoch in (1, args.epochs // 2):
            path = args.out if epoch == args.epochs else args.out.with_suffix(f".epoch-{epoch}.pt")
            torch.save(dict(version=1, weights=model.state_dict(), size=list(size), materials=materials,
                            snapshot=digest(args.snapshot), epochs=epoch, seed=args.seed), path)
        if args.track:
            args.out.with_suffix(".curve.json").write_text(json.dumps(curve, indent=2))


if __name__ == "__main__":
    main()
