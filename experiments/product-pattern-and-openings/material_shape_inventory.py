"""Inventory geometric model envelopes in the exact atlas client and test a silhouette cue."""

import argparse
from collections import Counter, defaultdict
from functools import lru_cache
from itertools import product
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from material_face_bank import turn
from material_track import check, read, write
from training.dataset import digest


UNIT = ((0, 0, 0, 16, 16, 16),)
ROOT = Path(__file__).resolve().parents[2]
PRODUCER_MANIFESTS = {"datasets/camera-relative/development.json": "train",
                      "datasets/camera-relative/secondary.json": "validation",
                      "datasets/pilot-01/validation.json": "validation"}
CONTROLS = ("oak_planks", "oak_slab", "oak_stairs", "oak_door", "oak_trapdoor", "oak_fence", "oak_fence_gate",
            "glass", "glass_pane", "water", "chest", "grass_block")


def resource_path(name):
    namespace, _, path = name.rpartition(":")
    return f"assets/{namespace or 'minecraft'}/models/{path}.json"


def rotate_box(box, origin, x, y):
    corners = []
    for corner in product(*zip(box[:3], box[3:], strict=True)):
        delta = [value - offset for value, offset in zip(corner, origin, strict=True)]
        spun = turn(turn(delta, "x", x), "y", y)
        corners.append([value + offset for value, offset in zip(spun, origin, strict=True)])
    points = np.asarray(corners)
    return tuple(points.min(0).tolist() + points.max(0).tolist())


@lru_cache(maxsize=None)
def fills_cube(boxes):
    if not boxes or any(min(box[:3]) < 0 or max(box[3:]) > 16 for box in boxes):
        return False
    if UNIT[0] in boxes:
        return True
    edges = [sorted({0, 16, *(box[axis] for box in boxes), *(box[axis + 3] for box in boxes)}) for axis in range(3)]
    midpoints = [(np.array(edge[1:]) + np.array(edge[:-1])) / 2 for edge in edges]
    samples = np.array(list(product(*midpoints)))
    bounds = np.asarray(boxes)[:, None, :]
    return bool(((samples >= bounds[..., :3]) & (samples <= bounds[..., 3:])).all(-1).any(0).all())


def normalized(boxes):
    return tuple(sorted(set(boxes)))


class ClientShapes:
    def __init__(self, jar):
        self.jar = jar
        self.names = set(jar.namelist())
        self.blockstates = {"minecraft:" + path.rsplit("/", 1)[1][:-5]: path for path in self.names
                            if path.startswith("assets/minecraft/blockstates/") and path.endswith(".json")}

    @lru_cache(maxsize=None)
    def elements(self, name):
        path = resource_path(name)
        if path not in self.names:
            return None
        data = json.loads(self.jar.read(path))
        if "elements" in data:
            return data["elements"]
        return self.elements(data["parent"]) if "parent" in data else None

    @lru_cache(maxsize=None)
    def model(self, name, x=0, y=0):
        elements = self.elements(name)
        if not elements or (x % 90 or y % 90):
            return None
        boxes = []
        for element in elements:
            if not element.get("faces"):
                continue
            box = tuple(element["from"] + element["to"])
            rotation = element.get("rotation", {})
            if rotation.get("angle"):
                # Slanted, rescaled and non-axis-aligned models need different geometry handling.
                return None
            boxes.append(rotate_box(box, (8, 8, 8), x, y))
        return normalized(boxes) if boxes else None

    def alternatives(self, entries):
        return [self.model(entry["model"], entry.get("x", 0), entry.get("y", 0))
                for entry in (entries if isinstance(entries, list) else [entries])]

    def classify(self, name):
        rules = json.loads(self.jar.read(self.blockstates[name]))
        if "variants" in rules and "multipart" not in rules:
            variants = [(props, boxes) for props, value in rules["variants"].items()
                        for boxes in self.alternatives(value)]
            measured = {fills_cube(boxes) for _, boxes in variants if boxes is not None}
            unresolved = sum(boxes is None for _, boxes in variants)
            if len(measured) == 2:
                kind = "mixed"
            elif unresolved or not measured:
                kind = "unknown"
            else:
                kind = "full_cube" if True in measured else "nonfull"
            return dict(shape=kind, mode="variants", entries=len(variants), unresolved=unresolved), variants
        if "multipart" not in rules or "variants" in rules:
            return dict(shape="unknown", mode="unrecognized", entries=0, unresolved=0), []
        options = [self.alternatives(rule["apply"]) for rule in rules["multipart"]]
        unresolved = sum(boxes is None for variations in options for boxes in variations)
        upper = normalized(box for variations in options for boxes in variations if boxes is not None for box in boxes)
        lower = normalized(box for rule, variations in zip(rules["multipart"], options, strict=True)
                           if "when" not in rule and len(variations) == 1 and variations[0] is not None
                           for box in variations[0])
        if fills_cube(lower) and not unresolved and all(
                min(box[:3]) >= 0 and max(box[3:]) <= 16 for box in upper):
            kind = "full_cube"
        elif upper and not unresolved and not fills_cube(upper) and all(
                min(box[:3]) >= 0 and max(box[3:]) <= 16 for box in upper):
            kind = "nonfull"
        else:
            kind = "unknown"
        return dict(shape=kind, mode="multipart_bounds", entries=sum(map(len, options)), unresolved=unresolved), [
            ("always", lower), ("max_over_all_parts", upper)]


def silhouette(boxes, axis):
    """Project the box union along one axis at sixteen texel centers, ignoring texture alpha."""
    other = [i for i in range(3) if i != axis]
    grid = np.stack(np.meshgrid(np.arange(16) + .5, np.arange(16) + .5, indexing="ij"), -1)
    low = np.asarray(boxes)[:, None, None, other]
    high = np.asarray(boxes)[:, None, None, [a + 3 for a in other]]
    return ((grid >= low) & (grid < high)).all(-1).any(0)


def iou(a, b):
    return float((a & b).sum() / max(1, (a | b).sum()))


def synthetic_measurement(fixtures):
    """Score distinguishability on exact source-model silhouettes, with no scene parsing."""
    required = {"oak_planks": "full_cube", "oak_slab": "mixed", "oak_stairs": "nonfull",
                "oak_door": "nonfull", "oak_trapdoor": "nonfull", "oak_fence": "nonfull", "glass_pane": "nonfull"}
    for name, expected in required.items():
        if fixtures[name][0]["shape"] != expected:
            raise ValueError(f"Source geometry check failed for {name}: {fixtures[name][0]}")

    def state(block, properties):
        return next(boxes for key, boxes in fixtures[block][1] if key == properties and boxes)

    cases = {
        "oak_half_slab_vs_same_texture_full_cube": (state("oak_slab", "type=bottom"), UNIT, (1, 0)),
        "oak_stair_vs_same_texture_full_cube": (state("oak_stairs", "facing=east,half=bottom,shape=straight"), UNIT, (1, 2)),
        "oak_slab_lower_vs_upper": (state("oak_slab", "type=bottom"), state("oak_slab", "type=top"), (1, 0)),
        "oak_door_closed_vs_open": (state("oak_door", "facing=east,half=lower,hinge=left,open=false"),
                                     state("oak_door", "facing=east,half=lower,hinge=left,open=true"), (1, 0)),
        "oak_trapdoor_closed_vs_open": (state("oak_trapdoor", "facing=east,half=bottom,open=false"),
                                         state("oak_trapdoor", "facing=east,half=bottom,open=true"), (2, 1)),
        "oak_max_connected_fence_vs_same_texture_full_cube": (state("oak_fence", "max_over_all_parts"), UNIT, (1, 0)),
        "glass_max_connected_pane_vs_glass_cube": (state("glass_pane", "max_over_all_parts"), UNIT, (1, 0)),
    }
    rows = {}
    for name, (query, alternative, axes) in cases.items():
        masks = [silhouette(query, axis) for axis in axes]
        costs = [iou(mask, silhouette(alternative, axis)) for mask, axis in zip(masks, axes, strict=True)]
        rows[name] = dict(view_axes=axes, target_pixels=[int(mask.sum()) for mask in masks],
                          target_iou=[1.0, 1.0], alternative_iou=costs,
                          first_view_tied=costs[0] == 1.0, second_view_breaks_tie=costs[0] == 1.0 and costs[1] < 1.0)
    if not any(row["second_view_breaks_tie"] for row in rows.values()):
        raise ValueError("Expected exact reference shapes to exercise one-face ambiguity")
    return rows


def producer_panel(root, manifest, fixed_split=None):
    """Read counts from frozen nonsealed frame receipts without opening images or label payloads."""
    by_kind, examples, splits = Counter(), defaultdict(list), Counter()
    rows = read(manifest)["frames"]
    for entry in rows:
        name = entry["id"]
        split = entry.get("split", fixed_split)
        if split not in ("train", "validation") or Path(name).name != name or name in (".", ".."):
            raise ValueError("Only nonsealed frame receipts are eligible")
        receipt = root / "frames" / name / "frame.json"
        check(receipt, entry["frame_sha256"])
        captured = read(receipt)
        if (captured["id"], captured["split"]) != (name, split):
            raise ValueError("Frame identity or split differs")
        counts = captured["counts"]["visible_block_kinds"]
        by_kind.update(counts)
        splits[split] += 1
        for kind, number in counts.items():
            if kind != "full_cube" and number:
                examples[kind].append((number, name))
    return dict(frames=len(rows), panel_sha256=digest(manifest), split_frames=splits, visible_by_geometry=by_kind,
                suggested_frames={kind: sorted(samples, reverse=True)[:3] for kind, samples in examples.items()})


def all_face_panels(runs):
    panels = {}
    for run in runs:
        material = read(run / "source-receipt.json")
        manifest = Path(material["paths"]["panel"])
        check(manifest, material["panel_sha256"])
        panels[run.name] = producer_panel(Path(material["paths"]["root"]), manifest)
    return panels


def historical_decorative_panel(release):
    manifest = release / "manifest.json"
    path = release / "floating-front-100-v1-decorative-noon.zip"
    with ZipFile(path) as archive:
        paths = set(archive.namelist())
    eligible = [row for row in read(manifest)["frames"] if row["split"] in ("train", "validation")
                and row["condition"] == "decorative" and row["lighting"] == "noon"]
    stats, splits = Counter(), Counter()
    for row in eligible:
        for file in ("rgb.png", "frame.json", "labels.npz", "labels.json"):
            if f"{row['directory']}/{file}" not in paths:
                raise ValueError(f"Historical release archive is missing {file} for {row['id']}")
        stats.update(row["counts"]["visible_block_kinds"])
        splits[row["split"]] += 1
    return dict(frames=len(eligible), manifest_sha256=digest(manifest), visible_by_geometry=stats, split_frames=splits)


def run(args):
    material = read(args.material / "source-receipt.json")
    info_path = Path(material["paths"]["atlas"]) / "atlas.json"
    info = read(info_path)
    check(info_path, material["atlas"]["metadata_sha256"])
    check(args.client, material["atlas"]["client_sha256"])
    assets = set(material["atlas_assets"])
    mapped, tinted_ids = set(), set()
    for entry in info["textures"]:
        if entry["id"] in assets:
            mapped.update(entry["face_blocks"])
            tinted_ids.update(entry["tinted_blocks"])
    with ZipFile(args.client) as archive:
        catalog = ClientShapes(archive)
        shapes = {name: catalog.classify(name) for name in sorted(catalog.blockstates)}
    if not mapped <= shapes.keys():
        raise ValueError("An atlas model-face ID lacks its pinned Java blockstate")
    by_status = defaultdict(Counter)
    lists = defaultdict(list)
    for name, (result, _) in shapes.items():
        group = "mapped" if name in mapped else "unmapped"
        by_status[group][result["shape"]] += 1
        by_status[group][result["mode"]] += 1
        by_status[group]["tinted_sprite"] += name in tinted_ids
        lists[group + "/" + result["shape"]].append(name)
    fixtures = {name: shapes["minecraft:" + name] for name in CONTROLS}
    write(args.output, dict(java_version=info["version"], atlas_sha256=material["atlas"],
                            script_sha256=digest(Path(__file__)),
                            rotate_code_sha256=digest(Path(__file__).with_name("material_face_bank.py")),
                            total_client_blockstate_ids=len(shapes), mapped_atlas_ids=len(mapped),
                            counts=by_status, by_model_shape=lists,
                            example_models={name: stats for name, (stats, _) in fixtures.items()},
                            synthetic_silhouettes=synthetic_measurement(fixtures), label_access=False,
                            all_face_panel_counts=all_face_panels(args.panels),
                            current_producer_reference_counts={name: producer_panel(args.producer_root, ROOT / name, split)
                                                               for name, split in PRODUCER_MANIFESTS.items()}
                            if args.producer_root else {},
                            historical_decorative_release=historical_decorative_panel(args.historical_release)
                            if args.historical_release else None))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--client", type=Path, required=True)
    parser.add_argument("--material", type=Path, required=True, help="Frozen material run with the pinned atlas receipt")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--panels", type=Path, nargs="*", default=[],
                        help="Optional receipt counts for existing nonsealed material runs")
    parser.add_argument("--producer-root", type=Path, help="Current dedicated-capture root for checked-in manifests")
    parser.add_argument("--historical-release", type=Path, help="Optional archived Floating Front 100 release")
    run(parser.parse_args())
