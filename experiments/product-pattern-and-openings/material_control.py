"""Known-period atlas-only stress control for multicolor texture matching."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from material_rank import FULL, GRID, LOCAL, PatternAtlas
from training.dataset import digest


def change(tile, condition):
    """Apply fixed channel gains, lighting gradients or chart phase errors."""
    tile = tile.reshape(GRID, GRID, 3)
    if condition == "dim":
        tile = .61 * tile + .035
    elif condition == "shaded":
        span = np.linspace(.50, .92, GRID)[:, None, None]
        tile = tile * span * np.array([1.12, .97, .84]) + .015
        tile = .80 * tile + .20 * np.roll(tile, 1, axis=0)
    elif condition == "phase_error":
        tile = np.roll(np.roll(tile, 2, axis=1), 1, axis=0)
    return np.asarray(tile.clip(0, 1).reshape(-1, 3), dtype=np.float32)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--atlas", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    raw = json.loads((args.atlas / "atlas.json").read_bytes())
    glazed = {block for row in raw["textures"] for block in row["face_blocks"] if block.endswith("_glazed_terracotta")}
    smooth = {"minecraft:" + name + "_concrete" for name in (
        "white", "orange", "magenta", "light_blue", "yellow", "lime", "pink", "gray",
        "light_gray", "cyan", "purple", "blue", "brown", "green", "red", "black")}
    vocabulary = glazed | smooth
    atlas = PatternAtlas(args.atlas, vocabulary)
    indices = atlas.base.eligible["atlas_closed"]
    tiles = atlas.base.templates[..., :3]
    rows = []
    for block in sorted(vocabulary):
        # The ordinary same-named vanilla sprite is a known input; tinted or multi-state
        # assets need a separate capture experiment.
        asset = "minecraft:block/" + block.removeprefix("minecraft:")
        index = atlas.assets.index(asset)
        if block not in atlas.base.catalogs["atlas_closed"][index]:
            raise ValueError(f"Unexpected synthetic atlas mapping for {asset}")
        for condition in ("exact", "dim", "shaded", "phase_error"):
            for crop, mask in (("whole_tile", FULL), ("central_quarter", LOCAL)):
                for orientation in (0, 1, 5):
                    samples = change(tiles[index, orientation], condition)[mask]
                    mean_query = samples.mean(0)
                    means = tiles[indices][:, :, mask].mean(2)
                    mean_score = ((means - mean_query)**2).sum(-1)
                    mean_rank = atlas.combine(mean_score, indices, "atlas_closed")["top"]
                    ranking = atlas.ranks(samples, samples, mask)["matches"]["closed"]
                    rows.append(dict(id=block, slice="glazed" if block in glazed else "smooth",
                                     condition=condition, crop=crop, orientation=orientation,
                                     ranks={"average_rgb": mean_rank, **{k: value["top"] for k, value in ranking.items()}}))
    counts = defaultdict(lambda: dict(examples=0, top1=defaultdict(int), top5=defaultdict(int)))
    for record in rows:
        key = "/".join(record[k] for k in ("slice", "condition", "crop"))
        counts[key]["examples"] += 1
        for arm, ranking in record["ranks"].items():
            counts[key]["top1"][arm] += int(ranking[0] == record["id"])
            counts[key]["top5"][arm] += int(record["id"] in ranking)
    result = dict(scope="Synthetic atlas-only recovery with the correct sprite family and unit crop known. "
                        "The 32-ID closed catalog includes every target. This control uses no Minecraft captures.",
                  atlas_sha256=digest(args.atlas / "atlas.json"), image_sha256=digest(args.atlas / "atlas.png"),
                  material_code_sha256=digest(Path(__file__).with_name("material_rank.py")),
                  condition_definitions=dict(exact="Known atlas orientation", dim="0.61 RGB gain plus 0.035 offset",
                      shaded="Brightness gradient plus warm channel gains and one texel blur",
                      phase_error="Test tile shifted two columns and one row with wrap"),
                  groups=counts, rows=rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2)
    print(json.dumps(counts, indent=2), flush=True)


if __name__ == "__main__":
    main()
