"""Join frozen affine winner material ranks to the independent geometry audit."""

import argparse
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path

import numpy as np

from evaluation.specialist_candidate_audit import AFFINE, ARMS, write_json
from training.dataset import digest


def run(args):
    receipt = json.loads((args.audit / "summary.json").read_text(encoding="utf-8"))
    owners_path = args.audit / "owners.jsonl"
    if digest(owners_path) != receipt["owner_jsonl_sha256"]:
        raise ValueError("Geometry owner audit changed")
    by_frame = defaultdict(list)
    with owners_path.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            by_frame[row["cohort"], row["frame_id"]].append(row)
    source = {}
    with gzip.open(args.material_winners, "rt", encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            key = row["cohort"], row["frame_id"]
            if key in source:
                raise ValueError(f"Duplicate material frame {key}")
            source[key] = row["winners"]
    if source.keys() != by_frame.keys():
        raise ValueError("Material and geometry frame sets differ")
    frames = defaultdict(list)
    for cohort, section in receipt["cohorts"].items():
        for row in section["frames"]:
            name = row["id"]
            path = args.audit / "candidates" / f"{name}.npz"
            if digest(path) != row["candidate_artifact_sha256"]:
                raise ValueError(f"Source proposal artifact changed for {name}")
            shift = np.asarray(row["placement"]["common_affine"][AFFINE]["registration"])
            with np.load(path, allow_pickle=False) as arrays:
                matched_winners = verify_winners(arrays, source[cohort, name], shift)
            counts = score_frame(by_frame[cohort, name], matched_winners)
            frames[cohort].append(dict(frame_id=name, family=row["family"], frozen_winners=len(matched_winners),
                                       **counts))
    result = {role: dict(frames=rows, **rollup(rows)) for role, rows in frames.items()}
    write_json(args.out, dict(material_winners_sha256=digest(args.material_winners),
                             geometry_report_sha256=digest(args.audit / "summary.json"),
                             scope="Same affine occupied voxels and supporting winner patches. Atlas variants are "
                                   "available only at affine winners. Owner labels and registration enter after "
                                   "both source ranks; all-arm unions are reference-only availability.",
                             cohorts=result))


def verify_winners(arrays, material_winners, shift):
    winner_mask = arrays[f"{AFFINE}_winner"]
    xyz = arrays[f"{AFFINE}_xyz"]
    matched = {}
    visited = set()
    for row in material_winners:
        x, y = row["evidence_xy"]
        position = np.asarray(row["relative_xyz"])
        if not winner_mask[y, x] or not np.array_equal(xyz[y, x], position) or (x, y) in visited:
            raise ValueError("Independent material and geometry winner builds differ")
        visited.add((x, y))
        matched[tuple(map(int, position + shift))] = row["ranks"]
    if len(visited) != int(winner_mask.sum()) or len(matched) != len(visited):
        raise ValueError("Material winners do not cover exactly the frozen geometry")
    return matched


def score_frame(owners, winners):
    counts = defaultdict(Counter)
    for row in owners:
        stages = row["modes"]["common_affine"]
        affine = stages[AFFINE]
        block_id = row["block_id"]
        primary = winners.get(tuple(row["xyz"]))
        if (primary is not None) != affine["any_exact_xyz"]:
            raise ValueError("Geometry and material position grading disagree")
        if affine["final_owned_xyz"]:
            legacy_ranks = primary["winner_and_legacy_crop"]["learned"]
            if (block_id in legacy_ranks[:1], block_id in legacy_ranks[:3]) != (
                    affine["final_owned_patch_top1"], affine["final_owned_patch_top3"]):
                raise ValueError("Geometry and material audit used different learned ranks")

        contexts = (primary or {}).keys() or ("winner_and_legacy_crop", "matched_full_crop", "matched_same_voxel_mask")
        for context in contexts:
            for rank in (1, 3, 5):
                legacy_bank = rank in (1, 3) and any(stages[arm][f"joint_top{rank}"] for arm in ARMS)
                owned_ranks = primary[context] if affine["final_owned_xyz"] else {}
                learned = block_id in owned_ranks.get("learned", [])[:rank]
                atlas = block_id in owned_ranks.get("atlas_closed", [])[:rank]
                fusion = block_id in owned_ranks.get("fusion_closed", [])[:rank]
                counts[(context, rank)].update(visible_owners=1, affine_owned_xyz=affine["final_owned_xyz"],
                    learned_on_winner=learned, atlas_on_winner=atlas, learned_or_atlas_on_winner=learned or atlas,
                    fusion_on_winner=fusion, learned_all_geometry=legacy_bank,
                    geometry_with_atlas=legacy_bank or atlas, geometry_plus_atlas_added=atlas and not legacy_bank,
                    geometry_with_fusion=legacy_bank or fusion, geometry_plus_fusion_added=fusion and not legacy_bank)
    return {f"{context}/top{rank}": {key: value for key, value in cell.items()
                                     if rank in (1, 3) or not key.startswith(("geometry_", "learned_all_geometry"))}
            for (context, rank), cell in counts.items()}


def rollup(rows):
    totals = defaultdict(Counter)
    for row in rows:
        for identifier, cell in row.items():
            if isinstance(cell, dict):
                totals[identifier].update(cell)
    return {"summary": totals}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("audit", "material-winners", "out"):
        parser.add_argument(f"--{option}", type=Path, required=True)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
