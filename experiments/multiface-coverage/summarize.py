"""Compress full-scan metadata into the scoped reproducibility receipt."""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

from inventory import WORKSTATIONS


def read(path):
    return json.loads(path.read_bytes())


def width(labels):
    return len({face["sprite"] for face in labels})


def block_group(row):
    return (row["block_id"], row["state"])


def collect_distinct(path, atlas_by_id):
    splits = defaultdict(Counter)
    count_by_id = Counter()
    groups = defaultdict(lambda: defaultdict(set))
    examples = {}
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            record = json.loads(line)
            frame = record["frame"]
            counts = splits[frame["split"]]
            per_frame = Counter()
            for block in record["blocks"]:
                faces = block["faces"]
                bid, state = block_group(block)
                count_by_id[bid] += 1
                per_frame[bid] += 1
                groups[bid]["family"].add(frame["family"])
                groups[bid]["layout"].add(frame["layout"])
                groups[bid]["split"].add(frame["split"])
                groups[bid]["state"].add(state)
                distinct = width(faces)
                counts[f"{distinct}_distinct_named_sprites"] += 1
                named = {face["direction"]: face["sprite"] for face in faces}
                counts["all_faces_linked_to_correct_atlas_id"] += all(
                    sprite in atlas_by_id[bid] for sprite in named.values())
                for direction in ("up", "down"):
                    if direction not in named:
                        continue
                    cap = named[direction]
                    sides = set(named.values()) - {cap}
                    counts[f"{direction}_and_distinct_side"] += bool(sides)
                    if sides:
                        groups[bid][direction].add(frame["id"])
            for bid, n in per_frame.items():
                if n > examples.get((frame["split"], bid), (0, ""))[0]:
                    examples[frame["split"], bid] = n, frame["id"]
    return dict(totals_by_split=splits,
                distinct_block_types=[dict(id=bid, frame_blocks=n,
                                           **{key: sorted(v) if key in {"split", "state"} else len(v)
                                              for key, v in groups[bid].items()},
                                           richest_samples={split: dict(blocks=example[0], frame=example[1])
                                                            for (split, i), example in sorted(examples.items())
                                                            if i == bid})
                                      for bid, n in count_by_id.most_common()])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("inventory", "atlas", "panel", "oracle", "log-panel", "log-oracle", "saved", "out"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    args = parser.parse_args()
    inventory = read(args.inventory / "inventory.json")
    atlas_by_id = defaultdict(set)
    atlas_path = args.atlas / "atlas.json"
    if hashlib.sha256(atlas_path.read_bytes()).hexdigest() != inventory["atlas_metadata_sha256"]:
        raise ValueError("Inventory used a different atlas")
    for sprite in read(atlas_path)["textures"]:
        for name in sprite["face_blocks"]:
            atlas_by_id[name].add(sprite["id"])
    state_rows = inventory["states"]
    special = Counter()
    for row in state_rows:
        name = row["block_id"].split(":", 1)[1]
        if name in WORKSTATIONS or name.startswith("stripped_") or name.endswith(("_log", "_stem", "_wood", "_hyphae")):
            special[name] += row["frame_blocks"]
    saved = read(args.saved)
    result = {key: inventory[key] for key in ("dataset", "plan_sha256", "client_sha256", "atlas_metadata_sha256",
                                             "primary_threshold", "total_frames", "distinct_frame_counts",
                                             "distinct_families", "distinct_layout_counts",
                                             "split_threshold_counts", "seconds")}
    result.update(collect_distinct(args.inventory / "distinct-blocks.jsonl", atlas_by_id))
    result["unique_variant_placements"] = sum(row["distinct_placements"] for row in state_rows)
    result["unique_complementary_states"] = sum(bool(row["distinct_frame_blocks"]) for row in state_rows)
    result["wanted_block_observations_even_without_complementarity"] = dict(sorted(special.items()))
    result["complementary_states"] = [row for row in state_rows if row["distinct_frame_blocks"]]
    result["source_saved"] = {name: {key: v for key, v in stats.items() if key != "frames"}
                              for name, stats in saved.items()}
    for name, score_path, panel_path in (("oracle", args.oracle, args.panel),
                                         ("log_oracle", args.log_oracle, args.log_panel)):
        oracle, panel = read(score_path), read(panel_path)
        result[name] = {key: v for key, v in oracle.items() if key != "frames"}
        result[name]["panel_families"] = {role: sorted({e["family"] for e in panel["frames"] if e["role"] == role})
                                         for role in oracle["summary"]}
        result[name]["frame_scores"] = [{key: v for key, v in row.items() if key != "targets"}
                                        for row in oracle["frames"]]
    result["code_sha256"] = {path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                             for path in sorted(Path(__file__).resolve().parent.glob("*.py"))}
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
