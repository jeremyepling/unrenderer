"""Compare material policies on all distinct charted signed faces of fixed placements."""

import argparse
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image
import torch

from material_combined_cues import ARMS as OLD_ARMS, matched_ids, ranked_rows
from material_face_bank import FaceBank, RELATIVE_THRESHOLD
from material_multiface import MIN_NORMAL_COSINE, MIN_SUPPORT, patch_candidates, replay, signed_face_mask, load_source_model
from material_rank import TEXTURED_THRESHOLD, PatternAtlas
from material_track import check, read, sample_chart_cells, write
from material_vocabulary_audit import indistinguishable_wax_pairs
from evaluation.training_report import trace
from training.dataset import digest, frame


NEW_ARMS = ("closed_all", "open_single", "open_all", "open_state", "open_state_verified",
            "relative_gray", "corroborated_gray", "gray_then_color")
ARMS = (*OLD_ARMS, *NEW_ARMS)
REGRESSIONS = {"minecraft:dark_oak_planks", "minecraft:green_terracotta", "minecraft:oak_log"}
COMPARISONS = ((*(("extra_faces", name) for name in NEW_ARMS),),
               (("open_single", "open_all"), ("open_all", "open_state"),
                ("open_state", "open_state_verified"),
                *(("open_all", name) for name in NEW_ARMS[-3:])))
PAIRS = COMPARISONS[0] + COMPARISONS[1]


def chart_faces(build, parent_xyz, votes, signs, reliable, packet, supports, rgb, normals, original):
    """Find one independent chart cell per supported sign after trying all of its source witnesses."""
    lookup = {tuple(xyz): i for i, xyz in enumerate(parent_xyz)}
    indexes = {lookup[tuple(block["xyz"])]: i for i, block in enumerate(build)}
    witnesses = defaultdict(list)
    for y, x in np.argwhere((votes >= 0) & reliable):
        index = indexes.get(int(votes[y, x]))
        if index is not None:
            witnesses[index, int(signs[y, x])].append((int(x), int(y)))
    requests, meta = [], []
    counts = Counter()
    for (index, sign), points in sorted(witnesses.items()):
        counts["source_signed_faces"] += 1
        if len(points) < MIN_SUPPORT:
            continue
        counts["supported_signed_faces"] += 1
        center = np.median(points, axis=0)
        for point in points:
            requests.append(dict(evidence_xy=point))
            meta.append((index, sign, point, float(np.abs(point - center).sum())))
    for i, block in enumerate(build):
        if original[i].get("chart"):
            x, y = block["evidence_xy"]
            sign = int(signs[y, x]) if reliable[y, x] else -1
            requests.append(dict(evidence_xy=(x, y)))
            meta.append((i, sign, (x, y), 0.0))
    if not requests:
        return [[] for _ in build], {}, counts
    keys, crops = sample_chart_cells(packet, supports, rgb, requests, normals)
    by_cell = defaultdict(list)
    for row, key in zip(meta, keys, strict=True):
        if key is not None:
            index, sign, point, distance = row
            by_cell[index, sign, key].append((distance, point))
    possible = defaultdict(list)
    for (index, sign, key), hits in by_cell.items():
        distance, point = min(hits)
        _, mask, _, side = crops[key]
        original_chart = original[index].get("chart")
        preferred = (original_chart is not None and (original_chart["id"], *original_chart["uv"]) == key
                     and tuple(build[index]["evidence_xy"]) == point)
        # Geometry and patch support select representatives before any material is ranked.
        quality = (-int(mask.sum()), -len(hits), -side, not preferred, distance, key)
        possible[index].append((quality, sign, key, point))
    chosen, used = [], set()
    for index, block in enumerate(build):
        faces, cells = set(), set()
        selected = []
        for _, sign, key, point in sorted(possible[index]):
            if sign in faces or key in cells:
                continue
            # A chart without a reliable original sign may preserve the prior observation.
            faces.add(sign)
            cells.add(key)
            used.add(key)
            selected.append((sign, key, point))
        if original[index].get("chart") and not selected:
            raise ValueError(f"Original usable chart could not be replayed at {block['xyz']}")
        chosen.append(selected)
        counts[f"blocks_with_{len(selected)}_crops"] += 1
    counts["selected_distinct_crops"] = sum(map(len, chosen))
    counts["unique_chart_cells_scored"] = len(used)
    return chosen, {key: crops[key] for key in sorted(used)}, counts


def source_frame(args, frozen, row, cached, combined, fixed, bank):
    name = row["id"]
    paths = {key: Path(value) for key, value in frozen["paths"].items()}
    rgbs = paths["root"] / "frames" / name / "rgb.png"
    build_path = paths["builds"] / f"{name}.json"
    check(build_path, row["adjacency_build_sha256"])
    if combined["build_sha256"] != row["adjacency_build_sha256"]:
        raise ValueError(f"Fixed geometry differs from the prior combined arm on {name}")
    build = read(build_path)
    roster = build["blocks"]
    if len(roster) != row["outputs"] or len({tuple(block["xyz"]) for block in roster}) != len(roster):
        raise ValueError(f"Fixed coordinate count changed on {name}")
    older = ranked_rows(args.combined / f"{name}.json.gz", combined["predictions_sha256"])
    original = ranked_rows(args.run / "source" / f"{name}.json.gz", row["source_rankings_sha256"])
    parent, centers, confidence, valid, normals, rotation, rays, _ = replay(
        rgbs, row["rgb_sha256"], cached, paths["charts"], fixed)
    parent_xyz = np.asarray([block["xyz"] for block in parent["blocks"]])
    votes, _ = patch_candidates(centers, confidence, valid, parent_xyz)
    signs, reliable = signed_face_mask(normals, rotation, rays)
    chart = paths["charts"] / name / "charts.json"
    check(chart, row["chart_sha256"])
    surface = chart.parent / "source-handoff/surfaces.json"
    check(surface, row["surface_sha256"])
    check(paths["charts"] / f"{name}.npz", row["fields_sha256"])
    with Image.open(rgbs) as image:
        rgb = np.asarray(image.convert("RGB"), dtype=np.float32) / 255
    supports = {plane["id"]: plane["support"] for plane in read(surface)["planes"]}
    evidence, crops, counts = chart_faces(roster, parent_xyz, votes, signs, reliable, read(chart), supports, rgb, normals, original)
    crop_scores = bank.score_crops(crops, rgb)
    output = args.out / f"{name}.json.gz"
    with gzip.open(output, "wt", encoding="utf-8", compresslevel=3) as stream:
        for block, old, saved, faces in zip(roster, original, older, evidence, strict=True):
            position, point = block["xyz"], block["evidence_xy"]
            original_winner = matched_ids(old["chart"]["full"])[0] if old.get("chart") else old["legacy"]["rgb_closed"][0]
            if any((r["xyz"], r["evidence_xy"]) != (position, point) for r in (old, saved)) or (
                     saved["ranks"][:2] != [block["block_id"], original_winner]):
                raise ValueError(f"Saved roster or material control differs on {name}/{position}")
            provenance = []
            if faces:
                signs, keys, points = zip(*faces, strict=True)
                values = [crop_scores[key] for key in keys]
                choices, proposed = bank.ranks(signs, values)
                counts["strong_face_proposal_attempts"] += proposed
                sprites = bank.matching_sprites(choices["open_state"], signs, values)
                for sign, key, point_on_face, value, sprite in zip(signs, keys, points, values, sprites, strict=True):
                    provenance.append(dict(sign=sign, chart=key, point=point_on_face, sprite=sprite,
                                           luma_std=value[3], relative_contrast=value[4]))
                state_winner = choices["open_state"]
                counts["state_winner_modeled"] += not bank.fallback[bank.lookup[state_winner]]
                counts["state_winner_uses_distinct_sprites"] += len(set(sprites)) > 1
            else:
                opened = old["legacy"]["rgb_open"][0]
                choices = {arm: opened for arm in NEW_ARMS}
                choices["closed_all"] = saved["ranks"][OLD_ARMS.index("extra_faces")]
                counts["open_legacy_fallback"] += 1
            ranks = [*saved["ranks"], *(choices[key] for key in NEW_ARMS)]
            for arm, result in choices.items():
                counts[arm + "/out_of_closed"] += not bank.closed[bank.lookup[result]]
            stream.write(json.dumps(dict(xyz=position, evidence_xy=point, ranks=ranks, faces=provenance),
                                    separators=(",", ":"), allow_nan=False) + "\n")
    return dict(id=name, predictions_sha256=digest(output), build_sha256=digest(build_path), counts=counts)


def source(args):
    start = perf_counter()
    torch.set_num_threads(1)
    if args.device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA requested and unavailable in this Python environment")
    input_path = args.run / "source-receipt.json"
    prior_path = args.combined / "source-receipt.json"
    frozen, prior = read(input_path), read(prior_path)
    check(input_path, prior["source_material_sha256"])
    if any(not receipt["complete"] or receipt["label_access"] for receipt in (frozen, prior)) or prior["arms"] != list(OLD_ARMS):
        raise ValueError("Expected complete and label-free frozen source predictions")
    panel_path = Path(frozen["paths"]["panel"])
    check(panel_path, prior["panel_sha256"])
    panel = read(panel_path)["frames"]
    if any(entry["split"] not in ("train", "validation") or Path(entry["id"]).name != entry["id"] for entry in panel):
        raise ValueError("Only nonsealed, frozen panels are allowed")
    cache_path = Path(frozen["paths"]["charts"]) / "receipt.json"
    cache_receipt = read(cache_path)
    if not cache_receipt["complete"]:
        raise ValueError("The source chart cache is incomplete")
    cache = {row["id"]: row for row in cache_receipt["frames"]}
    old = {row["id"]: row for row in prior["frames"]}
    rates = {row["id"]: row for row in frozen["frames"]}
    if rates.keys() != old.keys() or old.keys() != {row["id"] for row in panel} or old.keys() - cache.keys():
        raise ValueError("Material and chart products cover different panels")
    camera = Path(frozen["paths"]["checkpoint"]).parent
    check(camera / "baseline.pt", frozen["checkpoint_sha256"])
    checkpoint_hashes = {key: digest(camera / key) for key in ("baseline.pt", "camera.pt", "calibrated-depth.json")}
    fixed = load_source_model(camera)
    atlas = PatternAtlas(Path(frozen["paths"]["atlas"]), frozen["learned_vocabulary"])
    if atlas.base.receipt != frozen["atlas"] or atlas.assets != frozen["atlas_assets"]:
        raise ValueError("Material atlas differs from the frozen baseline")
    client_hash = check(args.client, atlas.base.receipt["client_sha256"])
    bank = FaceBank(atlas, args.client, args.device)
    args.out.mkdir(parents=True, exist_ok=False)
    rows = []
    for entry in panel[:args.prefix]:
        started = perf_counter()
        name = entry["id"]
        if rates[name]["rgb_sha256"] != entry["files"]["rgb.png"]:
            raise ValueError(f"RGB differs from frozen panel on {name}")
        row = source_frame(args, frozen, rates[name], cache[name], old[name], fixed, bank)
        row["seconds"] = perf_counter() - started
        rows.append(row)
        print(f"{len(rows)}/{len(panel)} {name} {row['counts']['selected_distinct_crops']} crops, {row['seconds']:.2f}s", flush=True)
    write(args.out / "source-receipt.json", dict(complete=args.prefix is None, label_access=False, arms=ARMS,
          source_material_sha256=digest(input_path), previous_combined_sha256=digest(prior_path),
          panel_sha256=digest(panel_path), chart_cache_sha256=digest(cache_path), atlas=frozen["atlas"],
          catalog=bank.facts(), client_sha256=client_hash, camera_inputs_sha256=checkpoint_hashes,
          code={path.name: digest(path) for path in (Path(__file__), Path(__file__).with_name("material_face_bank.py"))},
          match_device=args.device, replay_device="cpu", torch_version=torch.__version__,
          cuda_device=torch.cuda.get_device_name() if args.device == "cuda" else None,
          min_signed_support=MIN_SUPPORT, min_normal_cosine=MIN_NORMAL_COSINE, relative_threshold=RELATIVE_THRESHOLD,
          absolute_threshold=TEXTURED_THRESHOLD, counts=sum((row["counts"] for row in rows), Counter()),
          frames=rows, seconds=perf_counter() - start))


def record(bucket, expected, ranks, aliases):
    bucket["sample"] += 1
    for tag, target, match in (("exact", expected, ranks),
                               ("visual", aliases.get(expected, expected), [aliases.get(name, name) for name in ranks])):
        hits = {arm: guess == target for arm, guess in zip(ARMS, match, strict=True)}
        for arm, hit in hits.items():
            bucket[f"{arm}/{tag}"] += hit
        for before, after in PAIRS:
            prefix = f"{after}_vs_{before}/{tag}"
            bucket[prefix + "/gain"] += hits[after] and not hits[before]
            bucket[prefix + "/loss"] += hits[before] and not hits[after]


def grade_frame(args, frozen, entry, prediction, reference):
    name = entry["id"]
    build_path = Path(frozen["paths"]["builds"]) / f"{name}.json"
    check(build_path, prediction["build_sha256"])
    build = read(build_path)
    branch = frozen["selector_arm"]
    ref = reference.get("selectors", reference)[branch]
    if "build_sha256" in ref and ref["build_sha256"] != prediction["build_sha256"]:
        raise ValueError(f"Frozen registration changed on {name}")
    _, owners, visible = frame(Path(frozen["paths"]["root"]), entry, entry["split"])
    truth = {tuple(block["xyz_world"]): block["block_id"] for block in visible.values()}
    rosters = trace(build, owners, visible, ref["registration"])
    owner_grid = np.asarray(Image.fromarray(owners.astype(np.int32)).resize(tuple(build["evidence_size"]), Image.Resampling.NEAREST))
    ranks = ranked_rows(args.out / f"{name}.json.gz", prediction["predictions_sha256"])
    counts, groups = Counter(), defaultdict(Counter)
    regressions = defaultdict(Counter)
    for label in REGRESSIONS:
        regressions[label]["visible"] = sum(value == label for value in truth.values())
    counts["visible_outside_mapped_atlas"] = sum(value not in args.catalog for value in truth.values())
    for (world, (owned, learned)), block, row in zip(rosters.items(), build["blocks"], ranks, strict=True):
        if (row["xyz"], row["evidence_xy"], row["ranks"][0]) != (block["xyz"], block["evidence_xy"], learned):
            raise ValueError(f"Fixed positions or winning patch changed on {name}")
        expected = truth.get(world)
        local = {}
        for face in row["faces"]:
            x, y = face["point"]
            owner = int(owner_grid[y, x])
            if owner in visible and tuple(visible[owner]["xyz_world"]) == world:
                local[owner] = face["sprite"]
                counts["selected_anchors_photographed"] += 1
            counts["selected_anchors"] += 1
        if expected is None:
            continue
        scopes = ["coordinate"]
        if owned:
            scopes.append("photographed")
            if len(row["faces"]) > 1:
                scopes.append("photographed/multiple_selected")
        if local:
            scopes.append("selected_anchor_photographed")
        if len(local) > 1:
            scopes.append("multiple_distinct_photographed_faces")
            if len(set(local.values())) > 1:
                scopes.append("multiple_distinct_photographed_faces/different_selected_sprites")
        for scope in scopes:
            record(groups[scope], expected, row["ranks"], args.aliases)
        if expected in REGRESSIONS:
            out = regressions[expected]
            out["coordinate"] += 1
            out["photographed"] += owned
            out["multiple_distinct_photographed_faces"] += len(local) > 1
            for arm, guess in zip(ARMS, row["ranks"], strict=True):
                out[arm + "/coordinate"] += guess == expected
                out[arm + "/photographed"] += owned and guess == expected
    coordinate, photographed = groups["coordinate"], groups["photographed"]
    correct = coordinate["sample"]
    placement = dict(visible=len(truth), outputs=len(ranks), correct=correct, correct_id=coordinate["learned/exact"],
                     own=photographed["sample"], own_id=photographed["learned/exact"],
                     missing=len(truth) - correct, extras=len(ranks) - correct)
    if any(ref[key] != placement[key] for key in ("correct", "correct_id", "own", "own_id", "missing", "extras")):
        raise ValueError(f"Reference geometry and learned ID counts diverged on {name}")
    return dict(id=name, family=entry["family"], fit_overlap=reference.get("fit_family_overlap", False),
                placement=placement, counts=counts, groups=groups, target_ids=regressions)


def grade(args):
    start = perf_counter()
    receipt_path = args.out / "source-receipt.json"
    receipt = read(receipt_path)
    if (not receipt["complete"] and not args.smoke) or receipt["label_access"] or receipt["arms"] != list(ARMS):
        raise ValueError("Freeze complete source predictions before scoring")
    frozen = read(args.run / "source-receipt.json")
    check(args.run / "source-receipt.json", receipt["source_material_sha256"])
    panel_path = Path(frozen["paths"]["panel"])
    check(panel_path, receipt["panel_sha256"])
    meta = Path(frozen["paths"]["atlas"]) / "atlas.json"
    check(meta, frozen["atlas"]["metadata_sha256"])
    metadata = read(meta)
    args.aliases = indistinguishable_wax_pairs(metadata)
    assets = set(frozen["atlas_assets"])
    args.catalog = {name for sprite in metadata["textures"] if sprite["id"] in assets for name in sprite["face_blocks"]}
    panel = read(panel_path)["frames"]
    refs = {row["id"]: row for row in read(args.reference)["frames"]}
    predictions = {row["id"]: row for row in receipt["frames"]}
    if refs.keys() != {entry["id"] for entry in panel} or not predictions.keys() <= refs.keys():
        raise ValueError("Missing panel registrations")
    if receipt["complete"] and predictions.keys() != refs.keys():
        raise ValueError("Incomplete source predictions")
    rows = [grade_frame(args, frozen, entry, predictions[entry["id"]], refs[entry["id"]])
            for entry in panel if entry["id"] in predictions]
    summaries = {}
    for name, pool in (("all", rows), ("fit_disjoint", [row for row in rows if not row["fit_overlap"]])):
        placement = sum((Counter(row["placement"]) for row in pool), Counter())
        counts = sum((Counter(row["counts"]) for row in pool), Counter())
        groups, targets = defaultdict(Counter), defaultdict(Counter)
        for row in pool:
            for scope, values in row["groups"].items():
                groups[scope].update(values)
            for label, values in row["target_ids"].items():
                targets[label].update(values)
        den = placement["visible"] + placement["outputs"]
        typed = {arm: 2 * groups["coordinate"][arm + "/exact"] / den for arm in ARMS} if den else {}
        summaries[name] = dict(frames=len(pool), placement=placement, counts=counts, groups=groups,
                               typed_f1=typed, target_ids=targets)
    write(args.out / "scores.json", dict(source_sha256=digest(receipt_path), reference_sha256=digest(args.reference),
          grade_sha256=digest(Path(__file__)), smoke=args.smoke, summaries=summaries, frames=rows,
          seconds=perf_counter() - start))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    inference, scoring = (commands.add_parser(command) for command in ("source", "grade"))
    for command in (inference, scoring):
        command.add_argument("--run", type=Path, required=True)
        command.add_argument("--out", type=Path, required=True)
    inference.add_argument("--combined", type=Path, required=True)
    inference.add_argument("--client", type=Path, required=True)
    inference.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    inference.add_argument("--prefix", type=int)
    scoring.add_argument("--reference", type=Path, required=True)
    scoring.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.command == "source":
        if args.prefix is not None and args.prefix <= 0:
            parser.error("--prefix must be positive")
        with torch.inference_mode():
            source(args)
    else:
        grade(args)


if __name__ == "__main__":
    main()
