"""Read the development catalog for visible-block-training-v1."""

from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from itertools import zip_longest
import json
from math import prod
from pathlib import Path
import re
import stat
import sys
from types import ModuleType
from uuid import uuid4


DATASET = "visible-block-training-v1"
REVIEW_SPLITS = ("train", "validation")
RECIPE_MANIFEST = "visible-block-recipes-v1.json"
RECIPE_SOURCE = "visible_block_recipes.py"
# These hashes identify the frozen family split manifest and executable recipe.
# A hash supplied by the input directory cannot authorize either.
TRUSTED_RECIPE_SHA256 = {
    RECIPE_MANIFEST: "251a6e1edf256afd75513ac531f2b440f8a342f8fe650e291ffb251f54f0619b",
    RECIPE_SOURCE: "2a10473464a2c3eefef546ee247c1dc3c4a712e0bb39085d984cf5f63f28cf21",
}
SLUG = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")
SMALL_COMPONENT_LIMIT = 8
SPARSE_FILL_LIMIT = 0.16
GROUPS = (
    "Small elevated components",
    "Small detached components",
    "Disconnected parts",
    "Sparse geometry",
    "Other geometry",
    "Geometry unavailable",
)


def _ordinary_path(path, *, directory=False):
    try:
        details = path.lstat()
    except FileNotFoundError:
        return False
    if getattr(details, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT:
        return False
    is_expected_type = stat.S_ISDIR if directory else stat.S_ISREG
    return is_expected_type(details.st_mode)


def _read_json(path):
    if not _ordinary_path(path):
        raise ValueError(f"Expected a regular file at {path}")
    content = path.read_bytes()
    return json.loads(content), sha256(content).hexdigest()


def _approved_frames(plan, spec):
    family_splits = {}
    for archetype, families in spec["families"].items():
        for family in families:
            family_id, split = family["id"], family["split"]
            if (not SLUG.fullmatch(family_id) or family_id in family_splits
                    or split not in (*REVIEW_SPLITS, "test")):
                raise ValueError("Invalid family split entry in the recipe manifest")
            family_splits[family_id] = (archetype, split)

    approved = []
    seen_ids = set()
    for batch in plan["batches"]:
        for frame in batch:
            frame_id, split = frame["id"], frame["split"]
            family, archetype = frame["family"], frame["archetype"]
            if frame_id in seen_ids or not SLUG.fullmatch(frame_id):
                raise ValueError("Duplicate or invalid frame ID in the capture plan")
            seen_ids.add(frame_id)
            if family_splits.get(family) != (archetype, split):
                raise ValueError("Capture plan conflicts with the recipe family split")
            if split not in REVIEW_SPLITS:
                continue

            seed, member, palette = frame["seed"], frame["member"], frame["palette"]
            angle, lighting = frame["angle"], frame["lighting"]
            layout = f"{family}-{seed:02d}"
            variant = f"v{member}"
            expected_id = f"{layout}-{variant}-p{palette}-{angle}-{lighting}"
            if (frame["layout"] != layout or frame["variant"] != variant
                    or frame_id != expected_id or member not in (0, 1) or palette not in (0, 1)):
                raise ValueError("Invalid development frame identity in the capture plan")
            approved.append(frame)
    if len(seen_ids) != plan["frame_count"] or not approved:
        raise ValueError("Capture plan has an invalid frame count or no development frames")
    return approved


def _classify_geometry(cells):
    min_x, min_y, min_z = map(min, zip(*cells))
    max_x, max_y, max_z = map(max, zip(*cells))
    dimensions = [max_x - min_x + 1, max_y - min_y + 1, max_z - min_z + 1]
    fill = len(cells) / prod(dimensions)
    remaining = set(cells)
    components = []
    while remaining:
        pending = [remaining.pop()]
        size = 0
        lowest_y = pending[0][1]
        while pending:
            x, y, z = pending.pop()
            size += 1
            lowest_y = min(lowest_y, y)
            adjacent = ((x - 1, y, z), (x + 1, y, z), (x, y - 1, z),
                        (x, y + 1, z), (x, y, z - 1), (x, y, z + 1))
            for neighbor in adjacent:
                if neighbor in remaining:
                    remaining.remove(neighbor)
                    pending.append(neighbor)
        components.append((size, lowest_y))

    component_sizes = sorted((size for size, _ in components), reverse=True)
    small = [(size, y) for size, y in components if size <= SMALL_COMPONENT_LIMIT]
    elevated = [size for size, y in small if y > min_y]
    metrics = {
        "occupied_cells": len(cells),
        "bounding_dimensions": dimensions,
        "bounding_box_fill": round(fill, 4),
        "component_sizes": component_sizes,
        "small_elevated_components": len(elevated),
    }
    fill_text = f"Recipe occupies {fill:.1%} of its 3D bounding box."
    if len(components) > 1:
        if elevated:
            part_text = "part" if len(elevated) == 1 else "parts"
            reason = (f"Recipe has {len(elevated)} face-disconnected {part_text} of 1–{SMALL_COMPONENT_LIMIT} "
                      "cells entirely above the layout’s lowest occupied layer.")
            return GROUPS[0], reason, metrics
        if small:
            part_text = "part" if len(small) == 1 else "parts"
            reason = (f"Recipe has {len(small)} face-disconnected {part_text} of 1–{SMALL_COMPONENT_LIMIT} "
                      "cells at the layout’s lowest occupied layer.")
            return GROUPS[1], reason, metrics
        return GROUPS[2], f"Recipe has {len(components)} face-disconnected parts. {fill_text}", metrics
    if fill <= SPARSE_FILL_LIMIT:
        return GROUPS[3], fill_text, metrics
    return GROUPS[4], f"Recipe has one face-connected part. {fill_text}", metrics


def _geometry_by_variant(recipe_dir, source_sha, spec, approved):
    """Evaluate frozen recipes without opening captured geometry or image files."""
    recipe_path = recipe_dir / RECIPE_SOURCE
    if source_sha != TRUSTED_RECIPE_SHA256[RECIPE_SOURCE] or not _ordinary_path(recipe_path):
        return {}
    source = recipe_path.read_bytes()
    if sha256(source).hexdigest() != source_sha:
        return {}

    module = ModuleType(f"_dataset_review_recipe_{uuid4().hex}")
    module.__file__ = str(recipe_path)
    sys.modules[module.__name__] = module  # Required by dataclass during definition.
    try:
        exec(compile(source, module.__file__, "exec"), vars(module))
        module.SPEC = spec
        module.PALETTES = spec["palettes"]
        requested = {(frame["layout"], frame["member"]) for frame in approved}
        return {
            (layout.id, member): _classify_geometry(layout.scene(member, 0))
            for layout in module.iter_layouts() if layout.split in REVIEW_SPLITS
            for member in (0, 1) if (layout.id, member) in requested
        }
    finally:
        del sys.modules[module.__name__]


def _interleave(sequences):
    return [entry for row in zip_longest(*sequences) for entry in row if entry is not None]


def _review_order(rows):
    families = defaultdict(lambda: defaultdict(list))
    priority = {group: index for index, group in enumerate(GROUPS)}
    for row in rows:
        families[row["family"]][row["layout"]].append(row)

    def frame_order(row):
        return (priority[row["group"]], row["lighting"] != "noon", row["angle"] != "near-frontal",
                row["palette"], row["id"])

    family_queues = []
    for layouts in families.values():
        layout_queues = [sorted(entries, key=frame_order) for entries in layouts.values()]
        layout_queues.sort(key=lambda entries: frame_order(entries[0]))
        family_queues.append(_interleave(layout_queues))
    family_queues.sort(key=lambda entries: frame_order(entries[0]))
    return _interleave(family_queues)


def _frame_image(frame_dir):
    image_path = frame_dir / "rgb.png"
    if _ordinary_path(frame_dir, directory=True) and _ordinary_path(image_path):
        return image_path
    return None


def load_catalog(root: Path) -> tuple[list[dict], dict]:
    """Return approved development frames in review order and their catalog metadata."""
    root = root.resolve(strict=True)
    recipe_dir, frames_dir = root / "recipe", root / "frames"
    if not _ordinary_path(recipe_dir, directory=True) or not _ordinary_path(frames_dir, directory=True):
        raise ValueError("Expected regular recipe and frames directories in the dataset root")
    plan, plan_sha = _read_json(root / "plan.json")
    spec, recipe_sha = _read_json(recipe_dir / RECIPE_MANIFEST)
    if plan["dataset"] != DATASET or spec["version"] != DATASET:
        raise ValueError(f"Expected {DATASET} capture plan and recipe manifest")
    plan_recipe_hashes = plan["recipe_sha256"]
    if (recipe_sha != TRUSTED_RECIPE_SHA256[RECIPE_MANIFEST]
            or plan_recipe_hashes.get(RECIPE_MANIFEST) != recipe_sha):
        raise ValueError("Expected the frozen release family split manifest identified in the capture plan")
    approved = _approved_frames(plan, spec)
    geometry = _geometry_by_variant(recipe_dir, plan_recipe_hashes.get(RECIPE_SOURCE), spec, approved)

    # Limit parallel filesystem checks to the development paths already approved above.
    with ThreadPoolExecutor(max_workers=8) as workers:
        image_paths = list(workers.map(_frame_image, (frames_dir / frame["id"] for frame in approved)))
    rows = []
    missing_images = Counter()
    for frame, image_path in zip(approved, image_paths, strict=True):
        if image_path is None:
            missing_images[frame["split"]] += 1
            continue
        group, reason, stats = geometry.get((frame["layout"], frame["member"]), (
            GROUPS[-1], "The frozen recipe geometry is unavailable for this layout variant.", None
        ))
        row = {name: frame[name] for name in (
            "id", "family", "layout", "split", "archetype", "member", "variant",
            "palette", "palette_id", "angle", "lighting",
        )}
        row.update(group=group, reason=reason, image_path=str(image_path), geometry=stats)
        rows.append(row)

    return _review_order(rows), {
        "dataset": DATASET,
        "plan_sha256": plan_sha,
        "recipe_sha256": recipe_sha,
        "split_counts": dict(Counter(row["split"] for row in rows)),
        "planned_counts": dict(Counter(frame["split"] for frame in approved)),
        "missing_images": dict(missing_images),
        "family_count": len({row["family"] for row in rows}),
        "layout_count": len({row["layout"] for row in rows}),
        "group_counts": dict(Counter(row["group"] for row in rows)),
        "geometry_source": "frozen layout recipes" if geometry else None,
    }
