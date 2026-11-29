"""Freeze a small recipe-selected validation coverage probe for coplanar textures."""

import argparse
import json
from pathlib import Path
import subprocess
import sys

from training.dataset import digest


PRODUCER_REVISION = "c8e528a60b2fcba19c9b216dbffd07125360439a"
VIEWS = ("near-frontal", "left")


def freeze(root, producer):
    revision = subprocess.check_output(["git", "-C", str(producer), "rev-parse", "HEAD"], text=True).strip()
    if revision != PRODUCER_REVISION:
        raise ValueError("Select the pinned producer recipe")
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(producer / "training"))
    from visible_block_recipes import SPEC_PATH, iter_layouts

    frames = []
    selected = set()
    for layout in iter_layouts():
        if layout.split != "validation" or layout.family in selected or "mixed" not in layout.palette_ids:
            continue
        palette = layout.palette_ids.index("mixed")
        rows = []
        for view in VIEWS:
            name = f"{layout.id}-v0-p{palette}-{view}-noon"
            path = root / "frames" / name / "frame.json"
            if not path.is_file():
                break
            record = json.loads(path.read_text(encoding="utf-8"))
            if (record["id"], record["split"], record["family"], record["palette_id"]) != (
                    name, "validation", layout.family, "mixed"):
                raise ValueError(f"Capture is outside the requested coverage probe: {path}")
            rows.append(dict(id=name, family=layout.family, frame_sha256=digest(path)))
        if len(rows) == len(VIEWS):
            frames.extend(rows)
            selected.add(layout.family)

    if len(selected) != 8:
        raise ValueError("Expected eight validation families with an available mixed palette pair")
    return dict(role="mixed-texture-coverage-preflight", producer_split="validation",
                producer_revision=revision, recipe_sha256=digest(SPEC_PATH),
                scope="First available mixed-palette member-0 noon near-frontal and left pair per validation "
                      "family in producer order. Selected from recipes and existence of capture receipts. "
                      "This probe supplies coverage information and is not a new blinded inference holdout.", frames=frames)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "producer", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    contents = json.dumps(freeze(args.root, args.producer), indent=2)
    with args.out.open("x", encoding="utf-8") as output:
        output.write(contents + "\n")


if __name__ == "__main__":
    main()
