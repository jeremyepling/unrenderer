"""Replay background and support rules on frozen floating and V2 development builds."""

import argparse
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import numpy as np
from PIL import Image, ImageDraw


HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path[:0] = [str(REPO), str(REPO / "src"), str(HERE.parent / "realistic-v2-pilot")]

from evaluate import SHAPES, estimated_shape, reference_shape, registration
from training.dataset import digest, frame


BASELINE = "baseline"
WINS = ("correct", "correct_id", "own", "own_id", "extras")
COUNTS = ("visible", "output", *WINS, "missing")
OFFSETS = ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1))
SCOPES = {"grounded_exterior": "V2 exterior", "interior": "V2 interior", "floating": "V1 floating"}
TIER_NAMES = ("Full blocks", "Structural details", "Decorative details")


def read(path):
    return json.loads(path.read_bytes())


def write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def checked(path, sha):
    if digest(path) != sha:
        raise ValueError(f"Frozen input differs: {path}")
    return path


def by_id(receipt):
    rows = {row["id"]: row for row in receipt["frames"]}
    if len(rows) != len(receipt["frames"]):
        raise ValueError("Duplicate archived frame ID")
    return rows


def require_parity(actual, prior, name):
    if any(actual[key] != prior[key] for key in COUNTS):
        raise ValueError(f"Historical scoring parity failed: {name}")


def shifted(position, shift):
    return tuple(value + delta for value, delta in zip(position, shift, strict=True))


def positions(build):
    result = {tuple(block["xyz"]) for block in build["blocks"]}
    if len(result) != len(build["blocks"]):
        raise ValueError("Duplicate prediction coordinate")
    return result


def identity(block):
    return block["xyz"], block["evidence_xy"]


def choose(build, keep):
    return dict(build, blocks=[block for block in build["blocks"] if keep(block)])


def source_filters(rgb, parent, baseline, config):
    """This selection function receives only verified source RGB and saved RGB-only builds."""
    with Image.open(rgb) as photo:
        colors = np.array(photo.convert("RGB"), dtype=np.int16)
    height, width = colors.shape[:2]
    if (width, height) != tuple(4 * n for n in baseline["evidence_size"]):
        raise ValueError(f"Expected the existing native 4x4 patch grid: {rgb}")
    edge, tol = config["border_pixels"], config["rgb_tolerance"]
    sample = colors[:, 0]
    agrees = ((np.abs(colors[:, :edge] - sample[:, None]).max(axis=(1, 2)) <= tol)
              & (np.abs(colors[:, -edge:] - sample[:, None]).max(axis=(1, 2)) <= tol))
    red, green, blue = sample.T
    sky_row = (agrees & (blue >= config["min_blue"]) & (blue - red >= config["min_blue_minus_red"])
               & (green - red >= config["min_green_minus_red"]))
    sky_pixel = sky_row[:, None] & (np.abs(colors - sample[:, None]).max(axis=-1) <= tol)
    sky_patch = sky_pixel.reshape(height // 4, 4, width // 4, 4).all(axis=(1, 3))
    parent_positions = positions(parent)

    def supported(block):
        return any(shifted(block["xyz"], offset) in parent_positions for offset in OFFSETS)

    def other_than_sky(block):
        x, y = block["evidence_xy"]
        return not sky_patch[y, x]

    return {"source_filter": choose(baseline, other_than_sky),
            "source_isolated": choose(baseline, supported)}, int(sky_patch.sum())


def sample_owners(owners, evidence_size):
    return np.asarray(Image.fromarray(owners.astype(np.int32)).resize(
        tuple(evidence_size), Image.Resampling.NEAREST))


def owner_at(block, grid):
    x, y = block["evidence_xy"]
    return int(grid[y, x])


def score(build, grid, visible, truth, shift, categories):
    roster = {}
    shapes = {shape: Counter() for shape in SHAPES}
    support = Counter()
    sets = {key: set() for key in WINS}
    for block in build["blocks"]:
        placed = shifted(block["xyz"], shift)
        observed = visible.get(owner_at(block, grid))
        own = observed is not None and tuple(observed["xyz_world"]) == placed
        hit = truth.get(placed)
        certainty = "same_target" if own else "other_target" if observed else "no_target"
        support[f"{'correct' if hit else 'extra'}/{certainty}"] += 1
        roster[placed] = (block, certainty)
        if hit is None:
            sets["extras"].add(placed)
            shapes[estimated_shape(block["block_id"], categories)]["extras"] += 1
            continue
        sets["correct"].add(placed)
        if block["block_id"] == hit["block_id"]:
            sets["correct_id"].add(placed)
        if own:
            sets["own"].add(placed)
            if placed in sets["correct_id"]:
                sets["own_id"].add(placed)
    if len(roster) != len(build["blocks"]):
        raise ValueError("Duplicate coordinate after registration")
    for position, block in truth.items():
        counts = shapes[reference_shape(block)]
        counts["visible"] += 1
        counts["missing"] += position not in sets["correct"]
        for key in WINS[:-1]:
            counts[key] += position in sets[key]
    result = dict(visible=len(truth), output=len(roster), missing=len(truth) - len(sets["correct"]),
                  **{key: len(value) for key, value in sets.items()}, shapes=shapes, support=support)
    return result, sets, roster


def paired(before, after, truth, categories):
    _, original, old_roster = before
    _, candidate, new_roster = after
    gains, losses = Counter(), Counter()
    shapes = {shape: Counter() for shape in SHAPES}
    for key in WINS:
        for sign, totals, changed, roster in (
                ("gained", gains, candidate[key] - original[key], new_roster),
                ("lost", losses, original[key] - candidate[key], old_roster)):
            totals[key] = len(changed)
            for point in changed:
                shape = (estimated_shape(roster[point][0]["block_id"], categories) if key == "extras"
                         else reference_shape(truth[point]))
                shapes[shape][f"{key}_{sign}"] += 1
    return dict(gained=gains, lost=losses, shapes=shapes)


def read_cases(args, protocol):
    receipts = {key: read(checked(args.runs / path, sha)) for key, (path, sha) in protocol["inputs"].items()}
    indexed = {key: by_id(value) for key, value in receipts.items()}
    for key in ("floating_material", "v2_hybrid"):
        if not receipts[key]["complete"] or receipts[key]["label_access"]:
            raise ValueError(f"Expected complete source-only archived predictions: {key}")
    floating_models = {key: receipts["floating_geometry"]["inputs"][label]["sha256"] for key, label in (
        ("baseline.pt", "material_checkpoint"), ("camera.pt", "camera_checkpoint"),
        ("calibrated-depth.json", "affine_calibration"))}
    if floating_models != receipts["v2_hybrid"]["model_hashes"] or floating_models != receipts["v2_geometry"]["model_hashes"]:
        raise ValueError("Archived camera/material models or calibration differ across cohorts")
    proof = protocol["validation_sha256"]
    validation = read(checked(args.validation, proof))
    for name, entries, keys, count in (
            ("floating", receipts["floating_panel"]["frames"],
             ("floating_geometry", "floating_geometry_scores", "floating_material", "floating_material_scores"), 36),
            ("v2", validation["frames"], ("v2_hybrid", "v2_hybrid_scores", "v2_geometry"), 108)):
        ids = {row["id"] for row in entries}
        if len(entries) != count or len(ids) != count or any(ids != indexed[key].keys() for key in keys):
            raise ValueError(f"Archived {name} inputs cover different frames")
    return validation["frames"], receipts["floating_panel"]["frames"], indexed, floating_models


def load_builds(args, entry, archived, floating):
    name = entry["id"]
    if floating:
        geometry, material = (archived[key][name] for key in ("floating_geometry", "floating_material"))
        parent_path = args.runs / "product-camera-texture-36/builds/wide_multiplier" / f"{name}.json"
        roster_path = args.runs / "product-neighbor-filter-36/adjacency" / f"{name}.json"
        parent = read(checked(parent_path, geometry["saved_build_sha256"]))
        roster = read(checked(roster_path, material["build_sha256"]))
        predictions = args.runs / "combined-material-cues/product" / f"{name}.json.gz"
        with gzip.open(checked(predictions, material["predictions_sha256"]), "rt", encoding="utf-8") as stream:
            ranks = list(map(json.loads, stream))
        blocks = []
        for block, row in zip(roster["blocks"], ranks, strict=True):
            if identity(block) != identity(row) or block["block_id"] != row["ranks"][0]:
                raise ValueError(f"Material rows and adjacency placements differ: {name}")
            blocks.append(dict(block, block_id=row["ranks"][-2]))
        rgb_sha = geometry["rgb_sha256"]
        baseline = dict(roster, blocks=blocks)
    else:
        receipt = archived["v2_hybrid"][name]
        folder = args.runs / "realistic-v2-pilot/20261201/hybrid-v2/source"
        parent, baseline = (read(checked(folder / arm / f"{name}.json", receipt["builds"][arm]))
                            for arm in ("multiplier-parent", "extra-faces"))
        rgb_sha = receipt["rgb_sha256"]
    if baseline["evidence_size"] != parent["evidence_size"] or not positions(baseline) <= positions(parent):
        raise ValueError(f"Emitted roster does not belong to original parent: {name}")
    return parent, baseline, rgb_sha


def geometry_results(args, entry, archived, grid, visible, truth, categories, protocol):
    """Re-score saved pre-material oracles under each parent’s archived translation rule."""
    historical = archived["v2_geometry"][entry["id"]]
    folder = args.runs / "v2-diagnostics/20261202/geometry/all-cuda/builds"
    results = {}
    for arm in protocol["geometry_arms"]:
        path = folder / arm / f"{entry['id']}-filtered.json"
        build = read(checked(path, historical["builds"][arm]["filtered"]))
        prior = historical["arms"][arm]
        shift = tuple(prior["registration"])
        if tuple(build["evidence_size"]) != grid.shape[::-1]:
            raise ValueError("Saved geometry evidence grid differs")
        scored = score(build, grid, visible, truth, shift, categories)
        require_parity(scored[0], prior, f"{entry['id']} / {arm}")
        results[arm] = scored
    source = results["source"]
    return {arm: dict(result[0], paired=paired(source, result, truth, categories),
                      shift=historical["arms"][arm]["registration"]) for arm, result in results.items()}


def frame_result(args, entry, archived, floating, protocol, categories, frame_dir):
    name = entry["id"]
    root = args.floating_root if floating else args.grounded_root
    folder = root / "frames" / name
    parent, baseline, rgb_sha = load_builds(args, entry, archived, floating)
    rgb = checked(folder / "rgb.png", rgb_sha)
    arms, sky_patches = source_filters(rgb, parent, baseline, protocol["sky"])

    # Reference-assisted operations begin here. Source selections are already frozen.
    record = read(checked(folder / "frame.json", entry["frame_sha256"]))
    split = entry["split"] if floating else "validation"
    if floating and record["floor"] != "void":
        raise ValueError(f"Expected a floating V1 source frame: {name}")
    scope = "floating" if floating else {"exterior": "grounded_exterior", "interior": "interior"}[record["kind"]]
    _, owners, visible = frame(root, entry, split)
    truth = {tuple(block["xyz_world"]): block for block in visible.values()}
    grid = sample_owners(owners, baseline["evidence_size"])
    shift = registration(positions(parent), truth)
    parent_score, _, _ = score(parent, grid, visible, truth, shift, categories)
    arm_builds = {BASELINE: baseline, **arms, "oracle_target_support": choose(baseline, lambda block: owner_at(block, grid) > 0)}
    original = {tuple(block["xyz"]): block for block in baseline["blocks"]}
    if any(block != original.get(tuple(block["xyz"]))
           for build in arm_builds.values() for block in build["blocks"]):
        raise ValueError(f"A keep-only arm changed an archived block, ID, or witness: {name}")
    results = {arm: score(build, grid, visible, truth, shift, categories) for arm, build in arm_builds.items()}
    fixed = results[BASELINE][0]
    if floating:
        historical = archived["floating_geometry_scores"][name]
        expected = historical["selectors"]["adjacency"]
        historical_material = archived["floating_material_scores"][name]
        prior = dict(historical_material["placement"], output=expected["outputs"],
                     correct_id=historical_material["groups"]["coordinate"].get("extra_faces/exact", 0),
                     own_id=historical_material["groups"].get("photographed", {}).get("extra_faces/exact", 0))
        parent_prior = dict(visible=historical["visible"], output=historical["baseline_outputs"],
                            **{key: historical[f"baseline_{key}"] for key in WINS[:-1]})
        parent_prior.update(extras=parent_prior["output"] - parent_prior["correct"],
                            missing=parent_prior["visible"] - parent_prior["correct"])
    else:
        historical = archived["v2_hybrid_scores"][name]["arms"]
        expected = prior = historical["V1 hybrid, extra faces"]
        parent_prior = historical["V1 hybrid multiplier, before filtering"]
    if shift != tuple(expected["registration"]):
        raise ValueError(f"Unfiltered parent translation changed: {name}")
    require_parity(fixed, prior, name)
    require_parity(parent_score, parent_prior, f"{name} / parent")
    base = results[BASELINE]
    stats = {arm: dict(result[0], paired=paired(base, result, truth, categories)) for arm, result in results.items()}
    for arm, row in stats.items():
        if any(row["paired"]["gained"].values()):
            raise ValueError(f"Keep-only arm added cells or changed evidence: {name} / {arm}")
    if stats["oracle_target_support"]["paired"]["lost"]["own"]:
        raise ValueError(f"A photographed placement must have a positive first-hit owner: {name}")

    evidence = {"size": baseline["evidence_size"], "points": {}, "builds": arm_builds}
    for arm, (_, cells, roster) in results.items():
        evidence["points"][arm] = dict(
            retained_photo=[roster[p][0]["evidence_xy"] for p in sorted(cells["own"])],
            removed_extras=[base[2][p][0]["evidence_xy"] for p in sorted(base[1]["extras"] - cells["extras"])],
            removed_correct=[base[2][p][0]["evidence_xy"] for p in sorted(base[1]["correct"] - cells["correct"])],
            removed_photo=[base[2][p][0]["evidence_xy"] for p in sorted(base[1]["own"] - cells["own"])],
        )
    write(frame_dir / f"{name}.json", evidence)
    result = dict(id=name, scope=scope, split=split, family=entry["family"], tier=record.get("tier"),
                  shift=shift, sky_patches=sky_patches, arms=stats, parent=parent_score,
                  rgb=str(rgb), witness_file=(frame_dir / f"{name}.json").relative_to(args.out).as_posix())
    if not floating:
        result["geometry"] = geometry_results(args, entry, archived, grid, visible, truth, categories, protocol)
    return result


def aggregate_metrics(rows):
    shapes = {key: Counter() for key in SHAPES}
    shape_pairs = {key: Counter() for key in SHAPES}
    gains, losses, support = Counter(), Counter(), Counter()
    for row in rows:
        for key, value in row["shapes"].items():
            shapes[key].update(value)
        support.update(row["support"])
        if "paired" in row:
            gains.update(row["paired"]["gained"])
            losses.update(row["paired"]["lost"])
            for key, value in row["paired"]["shapes"].items():
                shape_pairs[key].update(value)
    return dict(**{key: sum(row[key] for row in rows) for key in COUNTS}, shapes=shapes, support=support,
                paired=dict(gained=gains, lost=losses, shapes=shape_pairs))


def aggregate(rows):
    arms = {arm: aggregate_metrics([row["arms"][arm] for row in rows]) for arm in rows[0]["arms"]}
    geometry = {arm: aggregate_metrics([row["geometry"][arm] for row in rows])
                for arm in rows[0].get("geometry", {})}
    return dict(frames=len(rows), families=len({row["family"] for row in rows}),
                visible=arms[BASELINE]["visible"], nonempty_sky=sum(bool(row["sky_patches"]) for row in rows),
                arms=arms, parent=aggregate_metrics([row["parent"] for row in rows]), geometry=geometry)


def select_examples(rows):
    objectives = {
        "Most extras removed by the sky cue": lambda r: r["arms"]["source_filter"]["paired"]["lost"]["extras"],
        "Most extras removed by the target-support oracle": lambda r: r["arms"]["oracle_target_support"]["paired"]["lost"]["extras"],
        "Most correct placements removed by the target-support oracle": lambda r: r["arms"]["oracle_target_support"]["paired"]["lost"]["correct"],
    }
    picked = {}
    for label, rank in objectives.items():
        used_families = {row["family"] for row in picked.values()}
        pool = [row for row in rows if row["family"] not in used_families]
        pool = pool or [row for row in rows if row["id"] not in {r["id"] for r in picked.values()}]
        if pool:
            best = max(pool, key=lambda row: (rank(row), row["id"]))
            if rank(best) == 0 and label == "Most extras removed by the sky cue":
                label = "Sky-cue example with no extras removed"
            picked[label] = best
    return picked


def example_image(root, row, points, out):
    width, height = 480, 300
    with Image.open(root / "frames" / row["id"] / "rgb.png") as opened:
        photo = opened.convert("RGB").resize((width, height), Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", (4 * width, height + 27), "#181b1d")
    caption = ImageDraw.Draw(canvas)
    ew, eh = points["size"]
    for i, (arm, title) in enumerate((("original", "Source RGB"), ("source_filter", "Clear-sky winners"),
                                     ("source_isolated", "Isolated winners"),
                                     ("oracle_target_support", "Outside target owners (oracle)"))):
        tile = photo.copy()
        draw = ImageDraw.Draw(tile)
        for group, color in (("retained_photo", "#4de8ca"), ("removed_extras", "#ff7b59"),
                             ("removed_correct", "#f7d75a"), ("removed_photo", "#e195ff")):
            for x, y in points["points"].get(arm, {}).get(group, []):
                px, py = (x + 0.5) * width / ew, (y + 0.5) * height / eh
                draw.ellipse((px - 1, py - 1, px + 1, py + 1), fill=color)
        canvas.paste(tile, (i * width, 27))
        caption.text((i * width + 8, 8), title, fill="white")
    canvas.save(out, quality=86, method=4)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for param in ("runs", "grounded-root", "floating-root", "out"):
        parser.add_argument(f"--{param}", required=True, type=Path)
    parser.add_argument("--validation", default=REPO / "datasets/realistic-v2/validation.json", type=Path)
    parser.add_argument("--smoke", action="store_true", help="One development frame from each scene context")
    args = parser.parse_args()
    mark = perf_counter()
    protocol_file = HERE / "protocol.json"
    protocol = read(protocol_file)
    grounded, floating, archived, model_hashes = read_cases(args, protocol)
    jobs = [(row, False) for row in grounded] + [(row, True) for row in floating]
    if args.smoke:
        jobs = [(next(row for row in grounded if row["family"] == family), False)
                for family in ("cantilever-villa", "library")] + [(floating[0], True)]

    # Shape catalog is reference-only and includes only selected development captures.
    catalogs = {False: defaultdict(set), True: defaultdict(set)}
    for entry, is_floating in jobs:
        root = args.floating_root if is_floating else args.grounded_root
        folder = root / "frames" / entry["id"]
        receipt = read(checked(folder / "frame.json", entry["frame_sha256"]))
        labels = read(checked(folder / "labels.json", receipt["files"]["labels.json"]))
        for block in labels["blocks"]:
            catalogs[is_floating][block["block_id"]].add(reference_shape(block))

    args.out.mkdir(parents=True, exist_ok=False)
    frame_dir = args.out / "witnesses"
    frame_dir.mkdir()
    rows = []
    for entry, is_floating in jobs:
        rows.append(frame_result(args, entry, archived, is_floating, protocol, catalogs[is_floating], frame_dir))
        if len(rows) % 24 == 0 or args.smoke:
            print(f"Scored {len(rows)}/{len(jobs)} development frames", flush=True)
    groups = {scope: [row for row in rows if row["scope"] == scope] for scope in SCOPES}
    if not args.smoke and {key: len(part) for key, part in groups.items()} != {
            "grounded_exterior": 72, "interior": 36, "floating": 36}:
        raise ValueError("Unexpected count for at least one verified scene context")
    cohorts = {}
    examples = []
    image_dir = args.out / "examples"
    image_dir.mkdir()
    for scope, selected in groups.items():
        tiers = ({name: [r for r in selected if r["tier"] == tier] for tier, name in enumerate(TIER_NAMES)}
                 if scope != "floating" else {split: [r for r in selected if r["split"] == split]
                                              for split in ("train", "validation")})
        cohorts[scope] = dict(aggregate(selected), label=SCOPES[scope],
                              breakdown={key: aggregate(part) for key, part in tiers.items() if part})
        for selection, row in select_examples(selected).items():
            root = args.floating_root if scope == "floating" else args.grounded_root
            path = image_dir / f"{row['id']}.webp"
            example_image(root, row, read(frame_dir / f"{row['id']}.json"), path)
            examples.append(dict(id=row["id"], scope=scope, selection=selection,
                                 image=path.relative_to(args.out).as_posix(), rgb=row["rgb"],
                                 witness_file=row["witness_file"], shift=row["shift"], arms={
                                     arm: {key: result[key] for key in (*COUNTS, "paired") if key in result}
                                     for arm, result in row["arms"].items()}))
    receipt = dict(cohorts=cohorts, examples=examples, frames=len(rows), smoke=args.smoke, device="cpu",
                   alignment="Maximum coordinate overlap with lexicographic tie break on the unfiltered parent. "
                             "Use its integer translation unchanged for all filters. Rotation is always zero.",
                   geometry_alignment="Saved camera/depth intervention builds have a distinct native placement origin. "
                                      "Use the corresponding unfiltered parent’s original translation-only fit.",
                   baseline="Archived V1 calibrated multiplier, 80% adjacency, pattern and chroma with extra faces",
                   protocol_sha256=digest(protocol_file), code_sha256=digest(Path(__file__)),
                   code_revision=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip(),
                   validation_sha256=protocol["validation_sha256"], input_receipt_hashes=protocol["inputs"],
                   model_hashes=model_hashes, elapsed_seconds=perf_counter() - mark)
    write(args.out / "scores.json", receipt)
    write(args.out / "frames.json", rows)


if __name__ == "__main__":
    main()
