"""Select an enriched, family-disjoint reference-only panel from the full V1 scan."""

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path

from inventory import WORKSTATIONS


def read(path):
    return json.loads(path.read_bytes())


def tags(block):
    name = block["block_id"].split(":", 1)[1]
    yield name
    if name.endswith(("_log", "_stem")):
        axis = block["state"].split("axis=", 1)[-1].split("]", 1)[0]
        yield f"log_axis_{axis}"
    if name in WORKSTATIONS:
        yield "workstation"
    directions = {face["direction"] for face in block["faces"]}
    for direction in directions & {"up", "down"}:
        yield direction


def _strength(block):
    pixels = sorted((face["visible_pixels"] for face in block["faces"]), reverse=True)
    return pixels[1], pixels[0]


def projected_coverage(face):
    corners = face["corners_px"]
    area = abs(sum(x * v - u * y for (x, y), (u, v) in zip(corners, corners[1:] + corners[:1]))) / 2
    return min(face["visible_pixels"] / area, 1.0) if area else 0.0


def log_targets(blocks):
    good = []
    for block in blocks:
        if not block["block_id"].endswith(("_log", "_stem")):
            continue
        usable_sprites = {f["sprite"] for f in block["faces"] if projected_coverage(f) >= .75}
        if len(usable_sprites) >= 2:
            good.append(block)
    return sorted(good, key=_strength, reverse=True)[:2]


def shortlist(blocks):
    """Keep strong repeats per exact state and side signature, with a fixed total budget."""
    by_signature = defaultdict(list)
    for block in blocks:
        key = block["state"], tuple(sorted(face["direction"] for face in block["faces"]))
        by_signature[key].append(block)
    groups = [sorted(bucket, key=_strength, reverse=True)[:2] for bucket in by_signature.values()]
    groups.sort(key=lambda bucket: _strength(bucket[0]), reverse=True)
    return [bucket[shift] for shift in (0, 1) for bucket in groups if len(bucket) > shift][:4]


def selected_entry(root, entry, role, targets, categories):
    frame_id = entry["id"]
    directory = root / "frames" / frame_id
    receipt = read(directory / "frame.json")
    if any(receipt[key] != entry[key] for key in ("split", "id", "family")):
        raise ValueError(f"Admitted receipt disagrees with plan for {frame_id}")
    return dict(role=role, **entry, categories=sorted(categories),
                targets=[dict(xyz_local=b["xyz_local"], block_id=b["block_id"], state=b["state"])
                         for b in targets],
                files={k: receipt["files"][k] for k in ("rgb.png", "labels.json", "labels.npz")})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "inventory", "out"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--logs-only", action="store_true")
    args = parser.parse_args()
    inventory = read(args.inventory / "inventory.json")
    available = {row["id"]: row for row in inventory["distinct_frames"]}
    candidates = {}
    input_hash = hashlib.sha256()
    with (args.inventory / "distinct-blocks.jsonl").open("rb") as stream:
        for line in stream:
            input_hash.update(line)
            record = json.loads(line)
            entry = record["frame"]
            selected = log_targets(record["blocks"]) if args.logs_only else shortlist(record["blocks"])
            if selected:
                candidates[entry["id"]] = (selected, {tag for b in selected for tag in tags(b)})
    if args.logs_only:
        available = {i: available[i] for i in candidates}
    if candidates.keys() != available.keys():
        raise ValueError("Inventory and distinct frame index differ")
    cohort = []
    strata = [("validation", "log_probe", 16)] if args.logs_only else [
        ("train", "discovery", 8), ("validation", "confirmation", 8)]
    for split, role, limit in strata:
        used_units, covered = set(), set()
        unit = "layout" if args.logs_only else "family"
        group = {i for i, row in available.items() if row["split"] == split}
        while group and len(used_units) < limit:
            def priority(i):
                entry = available[i]
                blocks, categories = candidates[i]
                return (len(categories - covered), len(categories), len(blocks),
                        sum(_strength(b)[0] for b in blocks), entry["lighting"] == "noon", i)

            frame_id = max(group, key=priority)
            entry = available[frame_id]
            targets, categories = candidates[frame_id]
            cohort.append(selected_entry(args.root, entry, role, targets, categories))
            used_units.add(entry[unit])
            covered.update(categories)
            group = {i for i in group if available[i][unit] not in used_units}
    if any(len({e["role"] for e in cohort if e["family"] == f}) > 1 for f in {e["family"] for e in cohort}):
        raise ValueError("Discovery/confirmation families overlap")
    result = dict(schema="unrenderer-reference-multiface-panel/v1", dataset=inventory["dataset"],
                  label_selected=True, threshold=inventory["primary_threshold"],
                  plan_sha256=inventory["plan_sha256"],
                  distinct_block_metadata_sha256=input_hash.hexdigest(),
                  frames=cohort)
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
