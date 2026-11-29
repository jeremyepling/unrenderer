import argparse
from collections import Counter
import json
from pathlib import Path

from training.dataset import frame


def score(build, visible):
    truth = {tuple(b["xyz_world"]): b["block_id"] for b in visible.values()}
    predicted = {tuple(b["xyz"]): b["block_id"] for b in build["blocks"]}
    if len(predicted) != len(build["blocks"]):
        raise ValueError("Duplicate output positions")
    shifts = Counter(tuple(a-b for a, b in zip(t, p)) for p in predicted for t in truth)
    shift = min(shifts, key=lambda s: (-shifts[s], s)) if shifts else (0, 0, 0)
    placed = {tuple(a+b for a, b in zip(p, shift)): m for p, m in predicted.items()}
    hits = placed.keys() & truth.keys()
    typed = sum(placed[p] == truth[p] for p in hits)
    total = len(predicted) + len(truth)
    return dict(registration=shift, correct=len(hits), missing=len(truth)-len(hits),
                extras=len(predicted)-len(hits), correct_id=typed,
                position_id_f1=2*typed/total if total else 1.0)


def main():
    parser = argparse.ArgumentParser()
    for arg in ("root", "snapshot", "build"):
        parser.add_argument("--" + arg, type=Path, required=True)
    parser.add_argument("--id", required=True)
    parser.add_argument("--split", choices=("train", "validation"), default="validation")
    args = parser.parse_args()
    entries = json.loads(args.snapshot.read_text())["frames"]
    entry = next(e for e in entries if e["id"] == args.id)
    _, _, visible = frame(args.root, entry, args.split)
    print(json.dumps(score(json.loads(args.build.read_text()), visible)))


if __name__ == "__main__":
    main()
