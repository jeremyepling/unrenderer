"""Audit the saved shape replay against its original learned material winner."""

import argparse
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path

import numpy as np
from PIL import Image

from training.dataset import digest, frame


REPO = Path(__file__).resolve().parents[2]
ROLES = ("development", "secondary")


def read(path):
    return json.loads(path.read_bytes())


def load_sprites(atlas):
    by_block = defaultdict(dict)
    with Image.open(atlas / "atlas.png") as image:
        sprites = image.convert("RGBA")
        for texture in read(atlas / "atlas.json")["textures"]:
            if not texture["face_blocks"]:
                continue
            x, y, width, height = texture["rect"]
            alpha = np.asarray(sprites.crop((x, y, x + width, y + height)))[..., 3]
            active = float((alpha > 0).mean())
            for name in texture["face_blocks"]:
                by_block[name][texture["id"]] = active
    return by_block


def audit(role, root, run, sprites, atlas_hashes):
    manifest_path = REPO / f"datasets/camera-relative/{role}.json"
    manifest = read(manifest_path)
    source_path = run / role / "source-receipt.json"
    grade_path = run / f"{role}-score.json"
    source, grade = read(source_path), read(grade_path)
    if (not source["complete"] or source["label_access"] or not grade["complete"]
            or digest(manifest_path) != source["fold_sha256"]
            or digest(source_path) != grade["source_sha256"]
            or any(source["atlas"][key] != value for key, value in atlas_hashes.items())):
        raise ValueError("Expected a full matched source and grading pair")
    scopes = defaultdict(Counter)
    examples = {"winning_patch": [], "winning_patch_and_crop": []}
    for entry, scored, saved in zip(manifest["frames"], grade["frames"], source["frames"], strict=True):
        if entry["id"] != scored["id"] or entry["id"] != saved["id"]:
            raise ValueError("Frame order differs between manifest and receipts")
        _, owner, visible = frame(root, entry, manifest["producer_split"])
        with Image.fromarray(owner.astype(np.int32)) as owner_image:
            grid = np.asarray(owner_image.resize(tuple(saved["evidence_size"]), Image.Resampling.NEAREST))
        if not np.array_equal(grid, owner[2::4, 2::4]):
            raise ValueError("Grading grid differs from native training patch centers")
        ids = {face: tuple(block["xyz_world"]) for face, block in visible.items()}
        truth = {tuple(block["xyz_world"]): block["block_id"] for block in visible.values()}
        prediction_path = run / role / f"{entry['id']}.json.gz"
        if digest(prediction_path) != saved["predictions_sha256"]:
            raise ValueError("Saved predictions have changed")
        with gzip.open(prediction_path, "rt", encoding="utf-8") as stream:
            for line in stream:
                row = json.loads(line)
                xyz = tuple(a + b for a, b in zip(row["xyz"], scored["fixed"]["registration"], strict=True))
                expected = truth.get(xyz)
                if expected is None:
                    continue
                x, y = row["evidence_xy"]
                face = int(grid[y, x])
                own = ids.get(face) == xyz
                if own and visible[face]["block_id"] != expected:
                    raise ValueError("Registered position and winning-patch owner disagree on truth ID")
                winner = row["predictions"][0]
                if not (expected.startswith("minecraft:") and winner.startswith("minecraft:")):
                    raise ValueError("Unexpected atlas or truth namespace")
                support = [
                    sum(ids.get(int(grid[py, px])) == xyz for px, py in crop) / len(crop)
                    for crop in row["projected_anchors"]
                ]
                verified = any(fraction >= .5 for fraction in support)
                for key, eligible in (("coordinate", True), ("winning_patch", own),
                                      ("verified_crop", verified), ("winning_patch_and_crop", own and verified)):
                    if eligible:
                        counts = scopes[key]
                        counts["positions"] += 1
                        counts["learned_exact_id"] += row["block_id"] == expected
                        counts["atlas_exact_id"] += winner == expected
                        counts["atlas_truth_in_top_set"] += expected in row["top_ties"][0]
                        counts["atlas_winner_same_sprite_set"] += (
                            bool(sprites[expected]) and sprites[winner].keys() == sprites[expected].keys())
                key = "winning_patch_and_crop" if verified else "winning_patch"
                cases = examples[key]
                if own and winner != expected and len(cases) < 3:
                    cases.append(dict(frame=entry["id"], xyz=xyz, truth=expected, atlas=winner,
                                      learned=row["block_id"], tied_ids=len(row["top_ties"][0]),
                                      same_block_crop_fractions=support,
                                      atlas_winner_candidate_sprite_alpha=sprites[winner]))
    for scope, denominator, exact in (
        ("coordinate", "exact_position", "unrestricted/exact_id"),
        ("winning_patch", "photographed_exact_position", "unrestricted/photographed_exact_id"),
    ):
        count = scopes[scope]
        if (count["positions"], count["atlas_exact_id"]) != (
                grade["summary"]["totals"][denominator], grade["summary"]["totals"][exact]):
            raise ValueError("Independently counted populations or IDs differ from grading receipt")
    return dict(manifest_sha256=digest(manifest_path), source_sha256=digest(source_path),
                grading_sha256=digest(grade_path), scopes=scopes, examples=examples)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for path in ("root", "run", "atlas", "out"):
        parser.add_argument(f"--{path}", type=Path, required=True)
    args = parser.parse_args()
    sprites = load_sprites(args.atlas)
    atlas_hashes = {"metadata_sha256": digest(args.atlas / "atlas.json"),
                    "png_sha256": digest(args.atlas / "atlas.png")}
    result = dict(audit_sha256=digest(Path(__file__)), atlas=atlas_hashes,
                  panels={role: audit(role, args.root, args.run, sprites, atlas_hashes) for role in ROLES})
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
