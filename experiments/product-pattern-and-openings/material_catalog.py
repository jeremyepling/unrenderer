"""Compare open material naming through the calibrated 26.3 full-cube atlas index."""

import argparse
from collections import Counter, defaultdict
import gzip
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image

from material_grade import record_counts
from material_rank import (LUMA, PATTERN_RERANK_SPRITES, TEXTURED_THRESHOLD, PatternAtlas,
                           describe, exposure_error, opponent, spatial_rgb)
from material_track import OUT, WORKSPACE, check, read, write

from evaluation.training_report import trace
from training.dataset import digest, frame


INDEX = WORKSPACE / "minecraft-image-reconstruction/benchmark/data/count-atlas-v1/placement-index-26.3.json.gz"
INDEX_SHA = "32f95873f5b10e0fa36023c149b4277a4b1f7a59fb77940ede120f9292f37ac6"
SIDES = ("north", "south", "east", "west")
UP_DOWN_Y = .70
SIDE_Y = .55
METHODS = ("rgb", "pattern", "chroma", "pattern_then_chroma")


def model_mapping(index, assets, alpha, directions):
    rows = []
    for asset, opaque in zip(assets, alpha, strict=True):
        texture = asset.rsplit("/", 1)[1]
        choices = {"minecraft:" + block for face in directions
                   for block in index["choices"][face].get(texture, ())} if opaque else set()
        rows.append(choices)
    return rows


def face_group(normal):
    y = normal[1] / max(np.linalg.norm(normal), 1e-8)
    if abs(y) < SIDE_Y:
        return "side"
    if y > UP_DOWN_Y:
        return "down"
    if y < -UP_DOWN_Y:
        return "up"
    return "all"


class PlacementAtlas:
    def __init__(self, atlas, index):
        self.atlas = atlas
        self.asset_ids = ["minecraft:" + asset.rsplit("/", 1)[1] for asset in atlas.assets]
        opacity = (atlas.base.templates[:, 0, :, 3] == 1).all(-1)
        directions = {"all": tuple(index["choices"]), "side": SIDES, "up": ("up",), "down": ("down",)}
        self.catalogs = {name: model_mapping(index, atlas.assets, opacity, faces) for name, faces in directions.items()}
        self.base_ids = np.flatnonzero([bool(ids) for ids in self.catalogs["all"]])
        self.facts = {name: dict(sprites=sum(bool(rows) for rows in catalog),
                                 materials=len(set.union(*catalog)),
                                 ambiguous_sprites=sum(len(rows) > 1 for rows in catalog))
                      for name, catalog in self.catalogs.items()}

    def rank(self, errors, categories, considered):
        candidate_ids = self.base_ids[considered]
        mapping = self.catalogs[categories]
        rot = errors.argmin(-1)
        costs = errors[np.arange(len(rot)), rot]
        order = np.argsort(costs, kind="stable")
        best = {}
        limit = np.inf
        for index in order:
            loss = float(costs[index])
            if loss > limit:
                break
            sprite = int(candidate_ids[index])
            for name in mapping[sprite]:
                # This is the archived full-cube rule for exact sprite aliases.
                key = (loss, name != self.asset_ids[sprite], name, sprite, int(rot[index]))
                best[name] = min(best.get(name, key), key)
            if len(best) >= 5:
                limit = sorted(best.values())[4][0]
        options = sorted(best.values())[:5]
        chosen_group = sorted(mapping[options[0][3]]) if options else []
        return dict(top=[option[2] for option in options], aliases=chosen_group,
                    sprite=[option[3:] for option in options])

    def scores(self, samples, mask):
        atlas = self.atlas
        ids = self.base_ids
        descriptor = describe(samples)
        rough = exposure_error((descriptor**2).sum(), atlas.base.descriptors[ids] @ descriptor,
                               atlas.base.energy[ids], len(descriptor))
        tiles = atlas.base.templates[ids][:, :, mask]
        colors = tiles[..., :3]
        opacity = tiles[..., 3]
        rgb = spatial_rgb(samples, colors, opacity, rough)
        gray = samples @ LUMA
        pattern, chroma = atlas.factor_errors(ids, mask, opacity, gray, opponent(samples, gray))
        return {"rgb": rgb, "pattern": pattern, "chroma": chroma}, gray.std() >= TEXTURED_THRESHOLD

    def options(self, scores, textured, category):
        use = np.flatnonzero([bool(self.catalogs[category][index]) for index in self.base_ids])
        result = {name: self.rank(values[use], category, use) for name, values in scores.items()}
        if not textured:
            result["pattern_then_chroma"] = result["chroma"]
            return result
        pattern = scores["pattern"][use]
        best_orientation = pattern.argmin(-1)
        row = np.arange(len(use))
        best = pattern[row, best_orientation]
        finalists = np.argsort(best, kind="stable")[:PATTERN_RERANK_SPRITES]
        orientation = best_orientation[finalists]
        candidate = use[finalists]
        score = np.full((len(candidate), 8), np.inf, dtype=np.float32)
        score[np.arange(len(candidate)), orientation] = best[finalists] + 4 * scores["chroma"][candidate, orientation]
        result["pattern_then_chroma"] = self.rank(score, category, candidate)
        return result


def geometry(run, frozen, source_row):
    name = source_row["id"]
    path = Path(frozen["paths"]["charts"]) / name / "charts.json"
    check(path, source_row["chart_sha256"])
    normals = {row["id"]: row["normal_camera"] for row in read(path)["charts"]}
    source = run / "source" / f"{name}.npz"
    check(source, source_row["sample_coordinates_sha256"])
    with np.load(source, allow_pickle=False) as packet:
        locations = packet["xy"]
    path = run / "source" / f"{name}.json.gz"
    check(path, source_row["source_rankings_sha256"])
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        records = [json.loads(line) for line in stream]
    return normals, locations, records


def rank_frame(run, frozen, row, bank):
    name = row["id"]
    normals, positions, ranks = geometry(run, frozen, row)
    rgb_path = Path(frozen["paths"]["root"]) / "frames" / name / "rgb.png"
    check(rgb_path, row["rgb_sha256"])
    with Image.open(rgb_path) as image:
        rgb = np.asarray(image.convert("RGB"), dtype=np.float32) / 255
    memo = {}
    choices = []
    for index, (rank, locations) in enumerate(zip(ranks, positions, strict=True)):
        chart = rank.get("chart")
        if chart is None:
            continue
        key = chart["id"], tuple(chart["uv"])
        if key not in memo:
            normal_category = face_group(normals[chart["id"]])
            mask = (locations >= 0).all(-1)
            x, y = locations[mask].T
            scores, textured = bank.scores(rgb[y, x], mask)
            all_atlas = bank.options(scores, textured, "all")
            facing = all_atlas if normal_category == "all" else bank.options(scores, textured, normal_category)
            memo[key] = dict(all=all_atlas, directional=facing, category=normal_category, textured=bool(textured))
        choices.append(dict(index=index, uv=key[1], chart=key[0], **memo[key]))
    if len(choices) != row["chart_covered"]:
        raise ValueError("Catalog comparison changed the frozen chart subset")
    return choices


def source(args, frozen):
    start = perf_counter()
    atlas = PatternAtlas(Path(frozen["paths"]["atlas"]), frozen["learned_vocabulary"])
    if atlas.base.receipt != frozen["atlas"] or atlas.assets != frozen["atlas_assets"]:
        raise ValueError("Open full-cube naming must use the exact frozen atlas")
    index = gzip.decompress(args.index.read_bytes())
    if sha256(index).hexdigest() != INDEX_SHA:
        raise ValueError("Expected the archived calibrated 26.3 full-cube placement index")
    index = json.loads(index)
    if (index["atlas_sha256"], index["client_sha256"], index["version"]) != (
            frozen["atlas"]["png_sha256"], frozen["atlas"]["client_sha256"], "26.3"):
        raise ValueError("Texture atlas and full-cube placement index mismatch")
    bank = PlacementAtlas(atlas, index)
    (args.out / "source").mkdir(parents=True, exist_ok=False)
    rows = []
    for entry in frozen["frames"]:
        now = perf_counter()
        name = entry["id"]
        rankings = rank_frame(args.run, frozen, entry, bank)
        path = args.out / "source" / f"{name}.json.gz"
        with gzip.open(path, "wt", encoding="utf-8", newline="\n", compresslevel=3) as output:
            for rank in rankings:
                output.write(json.dumps(rank, separators=(",", ":"), allow_nan=False) + "\n")
        rows.append(dict(id=name, chart_covered=len(rankings), source_ranks_sha256=digest(path),
                         categories=Counter(rank["category"] for rank in rankings), seconds=perf_counter() - now))
        print(f"{len(rows)}/{len(frozen['frames'])} {name}: {rows[-1]['seconds']:.2f}s", flush=True)
    write(args.out / "source-receipt.json", dict(complete=True, label_access=False,
          placement_index_sha256=INDEX_SHA, frozen_source_sha256=digest(args.run / "source-receipt.json"),
          scorer_code_sha256=digest(Path(__file__)), catalog_counts=bank.facts,
          catalog_supported={name: sorted(set.union(*values)) for name, values in bank.catalogs.items()},
          catalog_policy="Only opaque sprite atlas entries with matching calibrated full-unit face IDs. "
                         "All-direction union and source-normal family restriction share the same sprites and error formulas. "
                         "Prefer exact texture basename among aliases tied at the same error, otherwise lexical ID.",
          orientation_policy=f"Y below {-UP_DOWN_Y} up, above {UP_DOWN_Y} down, absolute Y below {SIDE_Y} union horizontal directions, otherwise union all. Unit source normal only.",
          seconds=perf_counter() - start, frames=rows))


def score_frame(args, entry, frozen, source_row, catalog_row, old_score, supported):
    name = entry["id"]
    path = args.out / "source" / f"{name}.json.gz"
    check(path, catalog_row["source_ranks_sha256"])
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        new = {rank["index"]: rank for rank in map(json.loads, stream)}
    _, _, originals = geometry(args.run, frozen, source_row)
    _, owners, visible = frame(Path(frozen["paths"]["root"]), entry, entry["split"])
    bp = Path(frozen["paths"]["builds"]) / f"{name}.json"
    check(bp, source_row["adjacency_build_sha256"])
    evidence = trace(read(bp), owners, visible, old_score["registration"])
    expected = {tuple(block["xyz_world"]): block["block_id"] for block in visible.values()}
    groups = defaultdict(Counter)
    for index, (point, (owned, learned)) in enumerate(evidence.items()):
        truth = expected.get(point)
        if truth is None:
            continue
        new_entry = new.get(index)
        original = originals[index]
        ranks = {"learned": original["learned"], "legacy_rgb_closed": original["legacy"]["rgb_closed"]}
        if new_entry is None:
            ranks.update({f"{catalog}_{method}": ranks["learned"] for catalog in ("closed", "open", "all", "directional") for method in METHODS})
            record_counts(groups["all_coordinate"], truth, ranks, "learned")
            if owned:
                record_counts(groups["all_owned"], truth, ranks, "learned")
            continue
        prior = original["chart"]["full"]["matches"]
        ranks.update({f"{catalog}_{method}": prior[catalog]["rgb_common" if method == "rgb" else method]["top"]
                      for catalog in ("closed", "open") for method in METHODS})
        ranks.update({f"{catalog}_{method}": new_entry[catalog][method]["top"]
                      for catalog in ("all", "directional") for method in METHODS})
        sections = ["all_coordinate", "chart_coordinate", "chart_coordinate/" + new_entry["category"]]
        if owned:
            sections += ["all_owned", "chart_owned", "chart_owned/" + new_entry["category"]]
        for section in sections:
            counter = groups[section]
            record_counts(counter, truth, ranks, "learned")
            counter["coverage/full_index"] += truth in supported["all"]
            counter["coverage/selected_direction"] += truth in supported[new_entry["category"]]
            for catalog in ("all", "directional"):
                for method in METHODS:
                    counter[f"{catalog}_{method}/winning_sprite_includes_truth"] += truth in new_entry[catalog][method]["aliases"]
    return dict(id=name, fit_family_overlap=old_score["fit_family_overlap"], groups=groups)


def grade(args, frozen):
    start = perf_counter()
    cpath = args.out / "source-receipt.json"
    catalog = read(cpath)
    if not catalog["complete"] or catalog["label_access"]:
        raise ValueError("The full material catalog predictions must be frozen before scoring")
    check(args.run / "source-receipt.json", catalog["frozen_source_sha256"])
    base_score = args.run / "scores.json"
    baseline = read(base_score)
    check(args.run / "source-receipt.json", baseline["source_receipt_sha256"])
    inputs = {key: {row["id"]: row for row in frames} for key, frames in (
        ("catalog", catalog["frames"]), ("source", frozen["frames"]), ("score", baseline["frames"]))}
    ppath = Path(frozen["paths"]["panel"])
    check(ppath, frozen["panel_sha256"])
    supported = {k: set(names) for k, names in catalog["catalog_supported"].items()}
    rows = [score_frame(args, entry, frozen, inputs["source"][entry["id"]], inputs["catalog"][entry["id"]],
                        inputs["score"][entry["id"]], supported) for entry in read(ppath)["frames"]]
    aggregate = {}
    for group, pool in (("all", rows), ("fit_disjoint", [row for row in rows if not row["fit_family_overlap"]])):
        counts = defaultdict(Counter)
        for row in pool:
            for section, values in row["groups"].items():
                counts[section].update(values)
        aggregate[group] = counts
    write(args.out / "scores.json", dict(frozen_results_sha256=digest(base_score), catalog_source_sha256=digest(cpath),
                                         seconds=perf_counter() - start, frames=rows, aggregate=aggregate))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("source", "grade"))
    parser.add_argument("--index", type=Path, default=INDEX)
    parser.add_argument("--run", type=Path, default=OUT)
    parser.add_argument("--out", type=Path, default=OUT.with_name("material-open-cubes"))
    args = parser.parse_args()
    frozen = read(args.run / "source-receipt.json")
    if not frozen["complete"] or frozen["label_access"]:
        raise ValueError("Must use a frozen complete material run")
    (source if args.action == "source" else grade)(args, frozen)


if __name__ == "__main__":
    main()
