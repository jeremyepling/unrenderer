"""Check phase search against an aligned and misaligned multicolor tile control."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from evaluation.material_atlas_probe import exposure_error
from material_control import change
from material_rank import GRID, LUMA, PatternAtlas, opponent
from training.dataset import digest


def normalize(values):
    centered = values - values.mean((-1, -2), keepdims=True)
    return centered / np.maximum(centered.std((-1, -2), keepdims=True), .018)


def pixel_features(rgb):
    luma = rgb @ LUMA
    norm = normalize(luma)
    edges = np.hypot(np.roll(norm, -1, -1) - np.roll(norm, 1, -1),
                     np.roll(norm, -1, -2) - np.roll(norm, 1, -2))
    return np.stack((norm, .45 * normalize(edges)), axis=-1), opponent(rgb, luma)


def distances(queries, bank):
    q = queries.reshape(len(queries), -1).astype(np.float32)
    b = bank.reshape(len(bank), -1).astype(np.float32)
    return (np.square(q).sum(1)[:, None] + np.square(b).sum(1) - 2 * q @ b.T) / q.shape[1]


def scores(query, bank, shifts):
    views = np.stack([np.roll(query, (y, x), (0, 1)) for y, x in shifts])
    query_pattern, query_color = pixel_features(views)
    bank_rgb, bank_pattern, bank_color = bank
    query_rgb = views.reshape(len(views), -1)
    templates = bank_rgb.reshape(len(bank_rgb), -1)
    rgb = exposure_error(np.square(query_rgb).sum(1)[:, None], query_rgb @ templates.T,
                         np.square(templates).sum(1), templates.shape[1])
    pattern = distances(query_pattern, bank_pattern)
    color = distances(query_color, bank_color)
    # Assume one mutually consistent pose for pattern and color per template.
    cell = pattern.argmin(axis=0)
    template = np.arange(len(cell))
    ranked = pattern[cell, template] + 4 * color[cell, template]
    return rgb.min(0), ranked, cell


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--atlas", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    meta = json.loads((args.atlas / "atlas.json").read_bytes())
    names = {block for row in meta["textures"] for block in row["face_blocks"]
             if block.endswith(("_glazed_terracotta", "_concrete"))}
    atlas = PatternAtlas(args.atlas, names)
    indices = atlas.base.eligible["atlas_closed"]
    texels = atlas.base.templates[indices, :, :, :3].reshape(-1, GRID, GRID, 3)
    patterns, colors = pixel_features(texels)
    bank = texels, patterns, colors
    shifts = sorted(((y, x) for y in range(-2, 3) for x in range(-2, 3)),
                    key=lambda pair: (abs(pair[0]) + abs(pair[1]), pair))
    groups = defaultdict(lambda: defaultdict(lambda: [0, 0]))
    for target in sorted(names):
        if not target.endswith("_glazed_terracotta"):
            continue
        template = atlas.assets.index("minecraft:block/" + target.removeprefix("minecraft:"))
        for appearance in ("exact", "dim", "shaded"):
            for given_shift in ((0, 0), (1, 2), (-1, 1), (2, -2)):
                for orientation in (0, 1, 5):
                    original = atlas.base.templates[template, orientation, :, :3]
                    query = np.roll(change(original, appearance).reshape(GRID, GRID, 3), given_shift, (0, 1))
                    group = appearance + ("/aligned" if given_shift == (0,0) else "/shifted")
                    for search, offsets in (("fixed", shifts[:1]), ("shift_search", shifts)):
                        rgb, factor, selected = scores(query, bank, offsets)
                        for method, values in (("rgb", rgb), ("pattern_color", factor)):
                            ranking = atlas.combine(values.reshape(-1, 8), indices, "atlas_closed")["top"]
                            total = groups[group][method + "_" + search]
                            total[0] += int(ranking[0] == target)
                            total[1] += 1
                        winner = factor.argmin()
                        phase = groups[group]["pattern_color_" + search + "_phase_accuracy"]
                        phase[0] += int(offsets[selected[winner]] == tuple(-x for x in given_shift))
                        phase[1] += 1
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(dict(scope="Synthetic full tile. Camera projection is already rectified. No captured results.",
                       manifest_sha256=digest(args.atlas / "atlas.json"), code_sha256=digest(Path(__file__)), search=shifts, groups=groups), stream, indent=2)
    print(json.dumps(groups, indent=2))


if __name__ == "__main__":
    main()
