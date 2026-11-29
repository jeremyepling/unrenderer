"""Score fixed checkpoints on a frozen development cohort and render ownership evidence."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
import torch

from evaluation.score import score
from training.dataset import digest, frame
from unrenderer.predict import DECODERS, predict


def trace(build, owners, visible, registration):
    sampled = np.asarray(Image.fromarray(owners.astype(np.int32)).resize(
        tuple(build["evidence_size"]), Image.Resampling.NEAREST))
    traced = {}
    for block in build["blocks"]:
        placed = tuple(a+b for a, b in zip(block["xyz"], registration))
        x, y = block["evidence_xy"]
        hit = visible.get(int(sampled[y, x]))
        own = hit is not None and tuple(hit["xyz_world"]) == placed
        traced[placed] = (own, block["block_id"])
    return traced


def panel(rgb, owners, visible, traced, path):
    with Image.open(rgb) as im:
        photo = im.convert("RGB")
        photo.thumbnail((580, 360))
    palette = np.zeros((int(owners.max())+1, 3), dtype=np.uint8)
    for fid, block in visible.items():
        pred = traced.get(tuple(block["xyz_world"]))
        color = (190, 66, 60)
        if pred:
            if pred[0] and pred[1] == block["block_id"]:
                color = (36, 192, 97)
            elif pred[0]:
                color = (251, 183, 54)
            else:
                color = (90, 152, 238)
        palette[fid] = color
    mask = Image.fromarray(palette[owners]).resize(photo.size, Image.Resampling.NEAREST)
    width, height = photo.size
    sheet = Image.new("RGB", (2*width, height+52), "white")
    sheet.paste(photo, (0, 22))
    sheet.paste(mask, (width, 22))
    draw = ImageDraw.Draw(sheet)
    draw.text((5, 4), "Source screenshot", fill="black")
    draw.text((width+5, 4), "Visible blocks after build registration", fill="black")
    draw.text((5, height+30), "Red: missing   Blue: coordinate hit from different evidence   Yellow: own block, wrong ID   Green: own block and ID", fill="black")
    sheet.save(path)


def summarize(rows):
    totals = Counter()
    for row in rows:
        for k in ("correct", "missing", "extras", "correct_id", "own", "own_id"):
            totals[k] += row[k]
    denom = 2*totals["correct"] + totals["missing"] + totals["extras"]
    return {**totals, "placement_f1": 2*totals["correct"]/denom if denom else 1,
            "typed_f1": 2*totals["correct_id"]/denom if denom else 1}


def main():
    parser = argparse.ArgumentParser()
    for arg in ("root", "snapshot", "out"):
        parser.add_argument("--"+arg, type=Path, required=True)
    parser.add_argument("--checkpoints", nargs="+", type=Path, required=True)
    parser.add_argument("--split", choices=("train", "validation"), default="validation")
    parser.add_argument("--decoder", choices=DECODERS, default="independent")
    args = parser.parse_args()
    torch.set_num_threads(1)
    args.out.mkdir(parents=True, exist_ok=False)
    frames = json.loads(args.snapshot.read_text())["frames"]
    if not frames or len({e["id"] for e in frames}) != len(frames):
        raise ValueError("Expected distinct cohort frames")
    results = []
    texture = []
    for checkpoint in args.checkpoints:
        rows = []
        for index, entry in enumerate(frames):
            rgb, owners, visible = frame(args.root, entry, args.split)
            build = predict(rgb, checkpoint, decoder=args.decoder)
            result = score(build, visible)
            traced = trace(build, owners, visible, result["registration"])
            truth = {tuple(b["xyz_world"]): b["block_id"] for b in visible.values()}
            rows.append(dict(id=entry["id"], family=entry["family"], **result,
                             own=sum(own for own, _ in traced.values()),
                             own_id=sum(own and material == truth.get(p)
                                        for p, (own, material) in traced.items())))
            if checkpoint == args.checkpoints[-1] and index in (0, len(frames)//2+1):
                name = entry["id"]+".png"
                panel(rgb, owners, visible, traced, args.out/name)
                texture.append(f"![{entry['id']}]({name})")
        results.append(dict(checkpoint=checkpoint.name, sha256=digest(checkpoint),
                            **summarize(rows), frames=rows))
    receipt = dict(snapshot=digest(args.snapshot), split=args.split, decoder=args.decoder,
                   torch=str(torch.__version__), checkpoints=results)
    (args.out/"scores.json").write_text(json.dumps(receipt, indent=2)+"\n")
    lines = ["# Direct reader checkpoint comparison", "",
             f"{len(frames)} {args.split} images from {len({e['family'] for e in frames})} template families. Counts are pooled across images. Registration maximizes coordinate overlap independently per build.", "",
             "| Checkpoint | Position F1 | Position + ID F1 | Missing | Extras | Correct positions | Correct IDs at position | Own photographed block | Own block + ID |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in results:
        lines.append(f"| {r['checkpoint']} | {r['placement_f1']:.2%} | {r['typed_f1']:.2%} | {r['missing']} | {r['extras']} | {r['correct']} | {r['correct_id']} | {r['own']} | {r['own_id']} |")
    lines += ["", "The two examples use predetermined manifest positions. The colored map paints visible reference blocks by their outcome. Extras are counted in the table. A blue hit means the winning image sample did not identify that photographed block.", "", *texture, "", "[Per-image metrics and artifact hashes](scores.json)"]
    (args.out/"README.md").write_text("\n".join(lines)+"\n")


if __name__ == "__main__":
    main()
