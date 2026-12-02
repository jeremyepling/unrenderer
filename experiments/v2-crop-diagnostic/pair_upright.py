"""Re-pair the frozen crop panel with saved source charts under the verified upright alignment."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

from run import FROZEN_VALIDATION, digest, read, read_checked, sample_chart_cells, write


ARMS = {"extra-faces": "closed", "extra-faces-gray-guard": "closed_guard",
        "same-crop-broad-atlas": "open"}
PURITY = .75


def registered(point, rotation, shift):
    x, y, z = point
    oriented = {0: (x, y, z), 90: (z, y, -x), -90: (-z, y, x), 180: (-x, y, -z)}[rotation]
    return tuple(a + b for a, b in zip(oriented, shift, strict=True))


def matched_charts(hybrid, rows, proof, alignment):
    name = proof["id"]
    match = {tuple(r["block_xyz"]): r for r in rows}
    witnesses = read(hybrid / "source/witnesses" / f"{name}.json", proof["evidence_sha256"])
    align = alignment["arms"]["extra-faces"]["yaw"]
    candidates, positions = [], 0
    for index, witness in enumerate(witnesses):
        world = registered(witness["xyz"], align["rotation"], align["shift"])
        if world not in match:
            continue
        positions += 1
        if witness["branch"] != "none":
            candidates.append((index, witness, match[world]))
    if not candidates:
        return positions, []
    builds = {}
    for arm, policy in ARMS.items():
        sha = proof["builds"][arm]
        saved = alignment["arms"][arm]
        if saved["build_sha256"] != sha or (saved["yaw"]["rotation"], saved["yaw"]["shift"]) != (
                align["rotation"], align["shift"]):
            raise ValueError(f"Material arm does not share the authenticated alignment: {name}/{arm}")
        builds[policy] = read(hybrid / "source" / arm / f"{name}.json", sha)["blocks"]
    result = []
    for index, witness, row in candidates:
        material = {}
        for policy, blocks in builds.items():
            block = blocks[index]
            if (block["xyz"], block["evidence_xy"]) != (witness["xyz"], witness["evidence_xy"]):
                raise ValueError(f"Source block and witness changed: {name}/{index}")
            material[policy] = block["block_id"]
        result.append((witness, row, material))
    return positions, result


def pair_frame(root, hybrid, name, hashes, chart, candidates):
    folder = root / "frames" / name
    labels = read(folder / "labels.json", hashes["labels.json"])
    by_id = {f["id"]: f["block"] for f in labels["faces"]}
    by_xyz = {tuple(b["xyz_world"]): b["id"] for b in labels["blocks"]}
    read_checked(folder / "labels.npz", hashes["labels.npz"])
    with np.load(folder / "labels.npz", allow_pickle=False) as maps:
        owners = maps["face_id"]
    face_to_block = np.zeros(int(owners.max()) + 1, dtype=int)
    for face, block in by_id.items():
        face_to_block[face] = block

    packet_path = hybrid / "charts" / name / "charts.json"
    packet = read(packet_path, chart["charts_sha256"])
    surfaces = read(packet_path.parent / "source-handoff/surfaces.json", packet["surfaces_sha256"])
    support = {p["id"]: p["support"] for p in surfaces["planes"]}
    field = hybrid / "charts" / f"{name}.npz"
    read_checked(field, chart["field_sha256"])
    with np.load(field, allow_pickle=False) as maps:
        normals = maps["normal"]
    rgb_path = folder / "rgb.png"
    read_checked(rgb_path, hashes["rgb.png"])
    with Image.open(rgb_path) as image:
        rgb = np.asarray(image.convert("RGB"), dtype=np.float32) / 255

    requested = [dict(evidence_xy=w["alternate_evidence"] if w["branch"] == "alternate" else w["evidence_xy"])
                 for w, _, _ in candidates]
    choices, cells = sample_chart_cells(packet, support, rgb, requested, normals)
    pairs = []
    for chart_cell, point, (witness, row, material) in zip(choices, requested, candidates, strict=True):
        if chart_cell is None:
            raise ValueError(f"Saved witness has no chart: {name}/{row['key']}")
        locations, keep, _, _ = cells[chart_cell]
        target = by_xyz[tuple(row["block_xyz"])]
        if by_id[row["face_id"]] != target:
            raise ValueError(f"Selected reference face ownership changed: {name}/{row['key']}")
        x, y = locations[keep].T
        sampled = owners[y, x]
        same_face = int((sampled == row["face_id"]).sum())
        same_block = int((face_to_block[sampled] == target).sum())
        patch_x, patch_y = point["evidence_xy"]
        xx, yy = 4 * patch_x + 2, 4 * patch_y + 2
        pairs.append(dict(id=name, key=row["key"], family=row["family"], tier=row["tier"], shape=row["shape"],
                          material=row["material"], branch=witness["branch"], chart_cell=chart_cell,
                          source_samples=len(sampled), reference_face_samples=same_face,
                          block_other_face_samples=same_block-same_face, same_block_samples=same_block,
                          other_block_samples=int((sampled != 0).sum())-same_block,
                          unlabeled_samples=int((sampled == 0).sum()),
                          witness_same_block=bool(face_to_block[owners[yy, xx]] == target),
                          source_first=material, oracle_first={p: row["predictions"][p][0] for p in material}))
    return pairs


def summarize(rows):
    counts = Counter(charts=len(rows))
    for row in rows:
        counts[row["branch"]] += 1
        for key in ("source_samples", "reference_face_samples", "block_other_face_samples", "same_block_samples",
                    "other_block_samples", "unlabeled_samples", "witness_same_block"):
            counts[key] += row[key]
        for key in ("same_block", "reference_face"):
            samples = row[f"{key}_samples"]
            counts[f"charts_with_any_{key}"] += samples > 0
            counts[f"charts_with_75pct_{key}"] += samples >= PURITY * row["source_samples"]
    scopes = {
        "all_coordinate_pairs": rows,
        "75pct_same_block": [r for r in rows if r["same_block_samples"] >= PURITY * r["source_samples"]],
        "75pct_selected_face": [r for r in rows if r["reference_face_samples"] >= PURITY * r["source_samples"]],
    }
    return dict(counts, recognition={scope: dict(
        observations=len(part),
        policies={policy: {origin: sum(row[origin][policy] == row["material"] for row in part)
                           for origin in ("source_first", "oracle_first")}
                  for policy in ARMS.values()}) for scope, part in scopes.items()})


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "hybrid", "crops", "alignment", "out"):
        cli.add_argument(f"--{name}", required=True, type=Path)
    args = cli.parse_args()
    if args.out.exists():
        raise ValueError("Choose a fresh output receipt")
    ranking_path = args.crops / "scores.json"
    ranking = read(ranking_path)
    sample = read(args.crops / "sample.json", ranking["sample_sha256"])
    if len(sample["rows"]) != 540 or sample["validation_sha256"] != FROZEN_VALIDATION:
        raise ValueError("Expected the original frozen 540-face panel")
    frozen = {r["key"]: (r["id"], r["face_id"], r["block_xyz"]) for r in sample["rows"]}
    ranked = {r["key"]: (r["id"], r["face_id"], r["block_xyz"]) for r in ranking["rows"]}
    if frozen != ranked:
        raise ValueError("Frozen panel differs from saved oracle rankings")
    source_path = args.hybrid / "source/receipt.json"
    source = read(source_path, ranking["hybrid_source_receipt_sha256"])
    alignment = read(args.alignment)
    if (alignment["validation_sha256"] != FROZEN_VALIDATION or not source["complete"] or source["label_access"]
            or alignment["hybrid_source_sha256"] != digest(source_path.read_bytes())):
        raise ValueError("Saved upright replays and frozen hybrid receipt differ")
    charts = read(args.hybrid / "charts/receipt.json", source["source_chart_sha256"])
    proofs = {r["id"]: r for r in source["frames"]}
    charts = {r["id"]: r for r in charts["frames"]}
    fits = {r["id"]: r for r in alignment["frames"]}
    if len(proofs) != 108 or proofs.keys() != fits.keys() or proofs.keys() != charts.keys():
        raise ValueError("Expected complete upright scoring and chart memberships")
    by_frame = defaultdict(list)
    for row in ranking["rows"]:
        by_frame[row["id"]].append(row)
    pairs, coordinates = [], Counter()
    for name, rows in by_frame.items():
        positions, candidates = matched_charts(args.hybrid, rows, proofs[name], fits[name])
        coordinates[rows[0]["tier"]] += positions
        if candidates:
            align = fits[name]["arms"]["extra-faces"]["yaw"]
            audited = pair_frame(args.root, args.hybrid, name, sample["frames"][name], charts[name], candidates)
            pairs.extend(dict(row, rotation=align["rotation"], shift=align["shift"]) for row in audited)
    historical = {r["key"] for r in ranking["source_pairs"]}
    upright = {r["key"] for r in pairs}
    result = dict(sample_sha256=ranking["sample_sha256"], ranking_sha256=digest(ranking_path.read_bytes()),
                  alignment_sha256=digest(args.alignment.read_bytes()), scorer_sha256=digest(Path(__file__).read_bytes()),
                  source_sha256=digest(source_path.read_bytes()), validation_sha256=FROZEN_VALIDATION,
                  sample_size=len(ranked), eligible_pairs=len(upright),
                  historical_pairs=len(historical), pairs_common=len(historical & upright),
                  pairs_added=len(upright-historical), pairs_removed=len(historical-upright),
                  registered_coordinate_matches=sum(coordinates.values()), overall=summarize(pairs),
                  tiers={tier: dict(registered_coordinate_matches=coordinates[tier],
                                    **summarize([r for r in pairs if r["tier"] == tier])) for tier in range(3)},
                  rows=pairs)
    write(args.out, result)
    print({k: v for k, v in result.items() if k != "rows"}, flush=True)


if __name__ == "__main__":
    main()
