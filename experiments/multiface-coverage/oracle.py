"""Grade one vs all faces on the same visible blocks with reference corners and ownership."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
from time import perf_counter
from zipfile import ZipFile

import numpy as np
from PIL import Image
import torch

from inventory import ALLOWED, DIRECTIONS, ModelSprites

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "product-pattern-and-openings"))
from material_face_bank import FaceBank, SIDES
from material_rank import PatternAtlas
from evaluation.material_atlas_probe import quad_samples


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def grade(cost, material, equivalent):
    least = cost.min()
    tied = cost <= least + 1e-6
    better = cost < cost[material] - 1e-6
    return dict(top_one=int(cost.argmin()) == material, in_top_tie=bool(tied[material]),
                top_tie_size=int(tied.sum()), rank=1 + int(better.sum()),
                visible_art_alias_top_one=bool(equivalent[cost.argmin()]),
                visible_art_alias_in_top_tie=bool((tied & equivalent).any()))


def grade_frame(entry, directory, model, bank, fingerprints, threshold):
    for filename, wanted in entry["files"].items():
        if digest(directory / filename) != wanted:
            raise ValueError(f"Frozen input changed on {entry['id']}/{filename}")
    label = json.loads((directory / "labels.json").read_bytes())
    if label["frame_id"] != entry["id"]:
        raise ValueError("Frame label ID mismatch")
    blocks = {tuple(block["xyz_local"]): block for block in label["blocks"]}
    with np.load(directory / "labels.npz") as labels:
        owners = labels["face_id"]
    with Image.open(directory / "rgb.png") as image:
        source = np.asarray(image.convert("RGB"), dtype=np.float32) / 255
    faces_by_owner = {}
    for face in label["faces"]:
        if face["visible_pixels"] >= threshold:
            faces_by_owner.setdefault(face["block"], []).append(face)
    results = []
    for target in entry["targets"]:
        block = blocks[tuple(target["xyz_local"])]
        bid, state = block["block_id"], block["state"]
        if (bid, state) != (target["block_id"], target["state"]) or block["geometry_kind"] != "full_cube":
            raise ValueError("Frozen target differs from reference metadata")
        sprites = model.resolve(bid, state)
        if sprites is None:
            raise ValueError("Frozen target does not resolve to a supported cube")
        faces = sorted(faces_by_owner[block["id"]], key=lambda f: (-f["visible_pixels"], f["direction"]))
        result = dict(target=target, face_coverage={})
        measured = []
        for face in faces:
            direction = face["direction"]
            rgb, mask = quad_samples(source, owners, face["id"], np.asarray(face["corners_px"]))
            result["face_coverage"][direction] = round(float(mask.mean()), 4)
            if mask.mean() >= .75:
                measured.append((direction, sprites[direction], rgb, mask))
        if len({sprite[1] for _, sprite, _, _ in measured}) < 2:
            result["skip"] = "fewer_than_two_distinct_sprites_after_coverage_filter"
            results.append(result)
            continue
        if bid not in bank.lookup:
            result["skip"] = "absent_from_atlas_bank"
            results.append(result)
            continue
        score = [bank.crop_batch(rgb[None], mask)[2][0] for _, _, rgb, mask in measured]
        face_costs = bank.face_costs(score)
        directions = [SIDES.index(DIRECTIONS[direction]) for direction, *_ in measured]
        costs = dict(one=face_costs[0], all=face_costs.mean(0),
                     joint=bank.state_costs(np.asarray(score), directions, face_costs))
        material = bank.lookup[bid]
        matching_layouts = np.ones(len(bank.state_names), dtype=bool)
        for dir_index, (_, sprite, _, _) in zip(directions, measured, strict=True):
            matching_layouts &= np.array([fingerprints[i] == sprite[1]
                                          for i in bank.state_sprites[:, dir_index]])
        equivalent = np.zeros(len(bank.names), dtype=bool)
        equivalent[material] = True
        equivalent[bank.state_names[matching_layouts]] = True
        layout_sprites = [bank.assets.index(sprites[direction][0]) for direction in DIRECTIONS]
        exact_layout = (bank.state_names == material) & (bank.state_sprites == layout_sprites).all(-1)
        result["exact_reference_layout_in_bank"] = bool(exact_layout.any())
        result["coherent_exact_visible_art_aliases"] = [bank.names[i] for i in np.flatnonzero(equivalent)
                                                         if i != material]
        result["scores"] = {}
        for arm, cost in costs.items():
            winner = int(cost.argmin())
            result["scores"][arm] = dict(**grade(cost, material, equivalent),
                                         winner=bank.names[winner],
                                         winner_modeled=not bool(bank.fallback[winner]),
                                         truth_cost=float(cost[material]), winner_cost=float(cost[winner]))
        result["atlas_modeled"] = not bool(bank.fallback[bank.lookup[bid]])
        result["faces"] = [dict(direction=d, sprite=s[0]) for d, s, _, _ in measured]
        results.append(result)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "client", "atlas", "panel", "out"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    args = parser.parse_args()
    start = perf_counter()
    torch.set_num_threads(1)
    panel = json.loads(args.panel.read_bytes())
    plan_path = args.root / "plan.json"
    if digest(plan_path) != panel["plan_sha256"]:
        raise ValueError("Frozen plan differs")
    plan = json.loads(plan_path.read_bytes())
    allow = {r["id"]: r for batch in plan["batches"] for r in batch if r["split"] in ALLOWED}
    if any(e["id"] not in allow or any(e[key] != allow[e["id"]][key] for key in ("split", "family"))
           for e in panel["frames"]):
        raise ValueError("Oracle panel includes a non-admitted frame")
    client_hash = digest(args.client)
    atlas = PatternAtlas(args.atlas, set())
    if client_hash != plan["client_sha256"] or client_hash != atlas.base.receipt["client_sha256"]:
        raise ValueError("Atlas, V1 plan and client JAR do not match")
    bank = FaceBank(atlas, args.client, args.device)
    summary = {entry["role"]: Counter() for entry in panel["frames"]}
    rows = []
    with ZipFile(args.client) as archive:
        model = ModelSprites(archive)
        fingerprints = [model.content(asset) for asset in bank.assets]
        for entry in panel["frames"]:
            frame_id = entry["id"]
            results = grade_frame(entry, args.root / "frames" / frame_id, model, bank, fingerprints,
                                  panel["threshold"])
            count = Counter(targets=len(results))
            for row in results:
                if "skip" in row:
                    count[row["skip"]] += 1
                    continue
                count["graded"] += 1
                count["exact_reference_layout_in_bank"] += row["exact_reference_layout_in_bank"]
                for arm, result in row["scores"].items():
                    count[f"{arm}/top_one"] += result["top_one"]
                    count[f"{arm}/in_top_tie"] += result["in_top_tie"]
                    count[f"{arm}/tied_first"] += result["top_tie_size"] > 1
                    count[f"{arm}/top_five"] += result["rank"] <= 5
                    for metric in ("visible_art_alias_top_one", "visible_art_alias_in_top_tie"):
                        count[f"{arm}/{metric}"] += result[metric]
                for arm in ("all", "joint"):
                    before, after = (row["scores"][a]["top_one"] for a in ("one", arm))
                    count[f"{arm}/gain"] += after and not before
                    count[f"{arm}/loss"] += before and not after
                    count[f"{arm}/loss_to_unmodeled"] += before and not after and not row["scores"][arm]["winner_modeled"]
            rows.append(dict(id=frame_id, family=entry["family"], role=entry["role"], counts=count,
                             targets=results))
            summary[entry["role"]].update(count)
            print(f"{frame_id}: {count['graded']}/{len(results)} usable, {perf_counter() - start:.1f}s", flush=True)
    results = dict(label_assisted=True, no_fit=True, panel_sha256=digest(args.panel), atlas=atlas.base.receipt,
                   bank=bank.facts(), client_sha256=client_hash, device=args.device,
                   scorer_sha256=digest(Path(__file__)), mask_coverage=.75,
                   summary=summary, frames=rows, seconds=round(perf_counter() - start, 2))
    args.out.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
