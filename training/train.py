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
    for _ in range(args.epochs):
        for entry in entries:
            rgb, owners, visible = frame(args.root, entry, "train")
            classes, xyz = targets(owners, visible, size, vocab)
            logits, positions = model(image_tensor(rgb, size)[None])
            labels = torch.from_numpy(classes)
            mask = labels > 0
            loss = F.cross_entropy(logits, labels[None])
            if mask.any():
                loss += F.smooth_l1_loss(positions[0, :, mask], torch.from_numpy(xyz)[:, mask])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(version=1, weights=model.state_dict(), size=list(size), materials=materials,
                    snapshot=digest(args.snapshot), epochs=args.epochs, seed=args.seed), args.out)


if __name__ == "__main__":
    main()
