"""Inventory reference-only, owned visible Minecraft cube faces from the admitted V1 release."""

import argparse
from collections import Counter, defaultdict
from functools import lru_cache
import hashlib
from io import BytesIO
import json
from pathlib import Path
import re
from time import perf_counter
from zipfile import ZipFile

from PIL import Image


THRESHOLDS = (16, 64, 128)
PRIMARY = 64
ALLOWED = {"train", "validation"}
DIRECTIONS = {"west": (-1, 0, 0), "east": (1, 0, 0), "down": (0, -1, 0),
              "up": (0, 1, 0), "north": (0, 0, -1), "south": (0, 0, 1)}
NORMAL_NAMES = {normal: name for name, normal in DIRECTIONS.items()}
WORKSTATIONS = set("""
    barrel blast_furnace brewing_stand cartography_table cauldron composter crafting_table
    enchanting_table fletching_table furnace grindstone lectern loom smithing_table smoker
    stonecutter anvil chipped_anvil damaged_anvil crafter
""".split())
STATE = re.compile(r"Block\{([^}]+)\}(?:\[([^\]]+)\])?")


def resource(identifier):
    return identifier if ":" in identifier else "minecraft:" + identifier


def pairs(value):
    return dict(part.split("=", 1) for part in value.split(",")) if value else {}


def turn(vector, axis, degrees):
    if degrees % 90:
        raise ValueError(f"Unsupported rotation {degrees}")
    x, y, z = vector
    for _ in range((degrees // 90) % 4):
        x, y, z = (x, z, -y) if axis == "x" else (-z, y, x)
    return x, y, z


class ModelSprites:
    """Resolve exact frozen states only when all variants give the same full-cube face mapping."""

    def __init__(self, archive):
        self.archive = archive
        self.names = set(archive.namelist())

    @lru_cache(maxsize=None)
    def document(self, folder, identifier):
        namespace, key = resource(identifier).split(":", 1)
        path = f"assets/{namespace}/{folder}/{key}.json"
        return json.loads(self.archive.read(path)) if path in self.names else {}

    @lru_cache(maxsize=None)
    def model(self, identifier):
        data = self.document("models", identifier)
        textures, elements = self.model(data["parent"]) if "parent" in data else ({}, [])
        return textures | data.get("textures", {}), data.get("elements", elements)

    @lru_cache(maxsize=None)
    def content(self, sprite):
        namespace, key = sprite.split(":", 1)
        stem = f"assets/{namespace}/textures/{key}.png"
        if stem not in self.names or stem + ".mcmeta" in self.names:
            return None
        with Image.open(BytesIO(self.archive.read(stem))) as source:
            if source.width != source.height:
                return None
            image = source.convert("RGBA")
        if image.getchannel("A").getextrema() != (255, 255):
            return None
        # Names alone can overcount duplicated artwork; canonicalize rotations and reflections.
        transforms = [image.tobytes(), *(image.transpose(method).tobytes() for method in Image.Transpose)]
        return image.width, hashlib.sha256(min(transforms)).hexdigest()

    def layout(self, spec):
        textures, elements = self.model(spec["model"])
        if len(elements) != 1:
            return None
        element = elements[0]
        faces = element.get("faces", {})
        if (element["from"] != [0, 0, 0] or element["to"] != [16, 16, 16]
                or element.get("rotation", {}).get("angle", 0) or faces.keys() != DIRECTIONS.keys()):
            return None
        result = {}
        for direction, face in faces.items():
            if face.get("uv", [0, 0, 16, 16]) != [0, 0, 16, 16] or face.get("tintindex", -1) >= 0:
                return None
            sprite = face.get("texture")
            seen = set()
            while isinstance(sprite, str) and sprite.startswith("#") and sprite not in seen:
                seen.add(sprite)
                sprite = textures.get(sprite[1:])
                if isinstance(sprite, dict):
                    sprite = sprite.get("sprite")
            if not isinstance(sprite, str) or sprite.startswith("#"):
                return None
            sprite = resource(sprite)
            fingerprint = self.content(sprite)
            if fingerprint is None:
                return None
            rotated = turn(turn(DIRECTIONS[direction], "x", spec.get("x", 0)), "y", spec.get("y", 0))
            result[NORMAL_NAMES[rotated]] = (sprite, fingerprint)
        return result

    @lru_cache(maxsize=None)
    def resolve(self, block_id, state):
        match = STATE.fullmatch(state)
        if not match or match[1] != block_id:
            raise ValueError(f"Block ID and live state differ {block_id} {state}")
        variants = self.document("blockstates", block_id).get("variants", {})
        properties = pairs(match[2])
        selected = [spec for key, spec in variants.items()
                    if all(properties.get(k) in values.split("|") for k, values in pairs(key).items())]
        if len(selected) != 1:
            return None
        specs = selected[0] if isinstance(selected[0], list) else selected
        layouts = [self.layout(spec) for spec in specs]
        if not layouts or layouts[0] is None or any(layout != layouts[0] for layout in layouts[1:]):
            return None
        return layouts[0]


def scan_frame(root, row, model, atlas_sprites, types):
    path = root / "frames" / row["id"] / "labels.json"
    data = json.loads(path.read_bytes())
    if data["frame_id"] != row["id"]:
        raise ValueError(f"Wrong frame metadata in {path}")
    faces_by_owner = defaultdict(dict)
    for face in data["faces"]:
        faces = faces_by_owner[face["block"]]
        direction, count = face["direction"], face["visible_pixels"]
        if direction not in faces or count > faces[direction]["visible_pixels"]:
            faces[direction] = face
    counts = {t: Counter() for t in THRESHOLDS}
    featured = []
    layout_variant = row["layout"], row["variant"], row["palette"]
    for block in data["blocks"]:
        bid, state = block["block_id"], block["state"]
        type_stats = types[bid, state]
        type_stats["families"].add(row["family"])
        type_stats["layouts"].add(row["layout"])
        type_stats["frame_blocks"] += 1
        faces = faces_by_owner.get(block["id"], {})
        large_faces = {dir_: face for dir_, face in faces.items() if face["visible_pixels"] >= THRESHOLDS[0]}
        cube = block["geometry_kind"] == "full_cube"
        sprites = model.resolve(bid, state) if cube else None
        type_stats["kinds"][block["geometry_kind"]] += 1
        for threshold, counter in counts.items():
            adequate = [d for d, face in large_faces.items() if face["visible_pixels"] >= threshold]
            counter["visible_blocks"] += 1
            if len(adequate) < 2:
                continue
            counter["two_directions"] += 1
            counter["two_directions_full_cube" if cube else "two_directions_partial"] += 1
            if not sprites:
                counter["unsupported_cube_state" if cube else "unsupported_partial"] += 1
                continue
            counter["supported"] += 1
            fingerprints = {sprites[d][1] for d in adequate}
            if len(fingerprints) < 2:
                counter["same_artwork"] += 1
                continue
            counter["distinct_artwork"] += 1
            if threshold != PRIMARY:
                continue
            combinations = tuple(sorted((direction, sprites[direction][0]) for direction in adequate))
            type_stats["distinct_frame_blocks"] += 1
            type_stats["distinct_families"].add(row["family"])
            type_stats["distinct_layouts"].add(row["layout"])
            type_stats["distinct_layout_variants"].add(layout_variant)
            type_stats["distinct_placements"].add((*layout_variant, *block["xyz_local"]))
            type_stats["face_combinations"][combinations] += 1
            if all(sprite in atlas_sprites for _, sprite in combinations):
                counter["all_distinct_faces_in_atlas"] += 1
            selected_faces = [dict(direction=d, sprite=sprites[d][0], **{
                k: faces[d][k] for k in ("id", "visible_pixels", "corners_px", "corner_visible")
            }) for d in adequate]
            featured.append(dict(state=state, block_id=bid, xyz_local=block["xyz_local"],
                                 xyz_world=block["xyz_world"], faces=selected_faces))
    return counts, featured


def typed_stats():
    return dict(frame_blocks=0, families=set(), layouts=set(), kinds=Counter(),
                distinct_frame_blocks=0, distinct_families=set(), distinct_layouts=set(),
                distinct_layout_variants=set(), distinct_placements=set(), face_combinations=Counter())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "client", "atlas", "out"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    args = parser.parse_args()
    started = perf_counter()
    plan = (args.root / "plan.json").read_bytes()
    atlas_content = (args.atlas / "atlas.json").read_bytes()
    atlas = json.loads(atlas_content)
    entries = atlas["textures"]
    atlas_sprites = {entry["id"] for entry in entries if entry.get("face_blocks")}
    client_hash = hashlib.sha256(args.client.read_bytes()).hexdigest()
    plan_data = json.loads(plan)
    if client_hash != plan_data["client_sha256"]:
        raise ValueError("Client JAR differs from the dataset plan")
    rows = [row for batch in plan_data["batches"] for row in batch if row["split"] in ALLOWED]
    if len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Duplicate admitted frame IDs")
    types = defaultdict(typed_stats)
    split_counts = defaultdict(lambda: {t: Counter() for t in THRESHOLDS})
    families = defaultdict(set)
    layouts = defaultdict(set)
    args.out.mkdir(parents=True, exist_ok=True)
    records = []
    with (args.out / "distinct-blocks.jsonl").open("w", encoding="utf-8") as stream, ZipFile(args.client) as archive:
        model = ModelSprites(archive)
        for i, row in enumerate(rows, start=1):
            if Path(row["id"]).name != row["id"]:
                raise ValueError("Invalid frame ID")
            counts, featured = scan_frame(args.root, row, model, atlas_sprites, types)
            for t, count in counts.items():
                split_counts[row["split"]][t].update(count)
            if featured:
                families[row["split"]].add(row["family"])
                layouts[row["split"]].add(row["layout"])
                records.append(dict(**row, distinct_blocks=len(featured),
                                    distinct_ids=sorted({block["block_id"] for block in featured})))
                stream.write(json.dumps(dict(frame=row, blocks=featured), separators=(",", ":")) + "\n")
            if i % 1000 == 0:
                print(f"{i}/{len(rows)} frames, {len(records)} with distinct cube faces, "
                      f"{perf_counter() - started:.1f}s", flush=True)
    data = dict(dataset=plan_data["dataset"], plan_sha256=hashlib.sha256(plan).hexdigest(),
                client_sha256=client_hash, atlas_metadata_sha256=hashlib.sha256(atlas_content).hexdigest(),
                primary_threshold=PRIMARY, total_frames=Counter(r["split"] for r in rows),
                distinct_frame_counts=Counter(r["split"] for r in records),
                distinct_families={k: sorted(v) for k, v in families.items()},
                distinct_layout_counts={k: len(v) for k, v in layouts.items()},
                split_threshold_counts=split_counts, distinct_frames=records,
                states=[dict(block_id=bid, state=state, **{k: len(v) if isinstance(v, set) else v
                                                        for k, v in values.items() if k != "face_combinations"},
                             face_combinations=[dict(faces=key, observations=n) for key, n in
                                                sorted(values["face_combinations"].items())])
                        for (bid, state), values in sorted(types.items())],
                seconds=round(perf_counter() - started, 2))
    (args.out / "inventory.json").write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    print(f"Inventoried {len(rows)} frames in {data['seconds']}s", flush=True)


if __name__ == "__main__":
    main()
