"""Count labeled smooth faces with a candidate textured neighbor and matched lighting views."""

import argparse
from collections import Counter, defaultdict, deque
import json
from pathlib import Path

from training.dataset import digest, frame


SMOOTH_SUFFIXES = ("_terracotta", "_concrete")
TEXTURED_SUFFIXES = ("_planks", "_bricks", "_tiles")
MIN_VISIBLE_PIXELS = 64


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def texture_group(block_id):
    material = block_id.removeprefix("minecraft:")
    if material == "terracotta" or (material.endswith(SMOOTH_SUFFIXES) and "glazed" not in material):
        return "smooth"
    if material == "bricks" or material.endswith(TEXTURED_SUFFIXES):
        return "textured"
    return "other"


def plane_groups(labels, visible):
    planes = defaultdict(dict)
    visibility = Counter()
    for face in labels["faces"]:
        block = visible.get(face["id"])
        if block is None or block["geometry_kind"] != "full_cube" or face["visible_pixels"] < MIN_VISIBLE_PIXELS:
            continue
        normal = tuple(face["normal_world"])
        axis = next(index for index, component in enumerate(normal) if component)
        plane = normal, face["corners_world"][0][axis]
        position = tuple(value for index, value in enumerate(block["xyz_world"]) if index != axis)
        if position in planes[plane]:
            raise ValueError("Expected one labeled full-cube face at a plane position")
        planes[plane][position] = texture_group(block["block_id"])
        visibility[block["id"]] += 1
    return planes, visibility


def distance_to_texture(cells):
    distance = {point: 0 for point, group in cells.items() if group == "textured"}
    queue = deque(distance)
    while queue:
        x, y = queue.popleft()
        for neighbor in ((x - 1, y), (x + 1, y), (x, y - 1), (x, y + 1)):
            if neighbor in cells and neighbor not in distance:
                distance[neighbor] = distance[x, y] + 1
                queue.append(neighbor)
    return distance


def lighting_pair(folder, record, labels):
    name = record.get("parent_id")
    if not name or name == record["id"]:
        return None
    if Path(name).name != name or name in (".", ".."):
        raise ValueError("Invalid parent capture identifier")
    parent = folder.parent / name
    receipt = parent / "frame.json"
    if not receipt.is_file():
        return dict(id=name, available=False)
    reference = read(receipt)
    if (reference["split"], reference["family"], reference["id"]) != (
            record["split"], record["family"], name):
        raise ValueError("Lighting parent must be in the same nonsealed family and split")
    if reference["lighting"] == record["lighting"]:
        return None
    geometry_files = ("labels.npz", "world-readback.json")
    for filename in (*geometry_files, "labels.json", "rgb.png"):
        if digest(parent / filename) != reference["files"][filename]:
            raise ValueError(f"Lighting parent artifact changed: {name}/{filename}")
    unchanged = all(reference["files"][key] == record["files"][key] for key in geometry_files)
    same_camera = read(parent / "labels.json")["camera"] == labels["camera"]
    return dict(id=name, available=True, lighting=reference["lighting"], exact_label_and_world_hashes=unchanged,
                exact_camera=same_camera, different_rgb=reference["files"]["rgb.png"] != record["files"]["rgb.png"],
                frame_sha256=digest(receipt), measured_rgb_change=record.get("mean_abs_visible_rgb_change_from_noon"))


def analyze(root, snapshot):
    manifest = read(snapshot)
    split = manifest["producer_split"]
    if split not in ("train", "validation"):
        raise ValueError("Use only producer train or validation cohorts")
    rows = []
    for entry in manifest["frames"]:
        rgb, _, visible = frame(root, entry, split)
        labels = read(rgb.parent / "labels.json")
        record = read(rgb.parent / "frame.json")
        counts = Counter()
        planes, visibility = plane_groups(labels, visible)
        for face_count in visibility.values():
            counts[f"full_cube_owners_with_{face_count}_faces"] += 1
        for cells in planes.values():
            distances = distance_to_texture(cells)
            has_texture = "textured" in cells.values()
            counts["eligible_full_cube_faces"] += len(cells)
            for point, group in cells.items():
                counts[group + "_faces"] += 1
                if group == "smooth":
                    distance = distances.get(point)
                    counts["smooth_with_textured_on_plane"] += has_texture
                    counts["smooth_with_textured_connected"] += distance is not None
                    counts["smooth_with_textured_one_step"] += distance == 1
                    counts["smooth_with_textured_three_steps"] += distance is not None and distance <= 3
        pair = lighting_pair(rgb.parent, record, labels)
        counts["frames_with_smooth"] += counts["smooth_faces"] > 0
        counts["frames_with_connected"] += counts["smooth_with_textured_connected"] > 0
        counts["exact_lighting_pairs"] += bool(pair and pair["available"] and pair["exact_label_and_world_hashes"]
                                                and pair["exact_camera"] and pair["different_rgb"])
        rows.append(dict(id=entry["id"], family=entry["family"], counts=dict(counts), lighting_pair=pair))
    totals = Counter()
    for row in rows:
        totals.update(row["counts"])
    return dict(snapshot_sha256=digest(snapshot), producer_split=split, script_sha256=digest(Path(__file__)),
                scope="Reference-only census of visible full-cube unit faces. Material IDs are proxies for "
                      "available texture. Connectivity follows observed face neighbors on one signed plane. "
                      "No inference accuracy or shadow robustness is measured.",
                min_visible_pixels=MIN_VISIBLE_PIXELS, smooth_suffixes=SMOOTH_SUFFIXES,
                textured_suffixes=TEXTURED_SUFFIXES, totals=dict(totals), frames=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "snapshot", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    result = analyze(args.root, args.snapshot)
    with args.out.open("x", encoding="utf-8") as output:
        json.dump(result, output, indent=2, allow_nan=False)
        output.write("\n")
    print(json.dumps(result["totals"]))


if __name__ == "__main__":
    main()
