"""Freeze a family-disjoint development holdout inside the producer training pool."""
import argparse
from hashlib import sha256
import json
from pathlib import Path


VIEWS = {
    "train": ("03-v0-p0-near-frontal", "12-v1-p1-left"),
    "development": ("07-v0-p0-near-frontal", "18-v1-p1-left"),
}


def freeze(root, recipe, out):
    spec = json.loads(recipe.read_text(encoding="utf-8"))
    cohorts = {role: [] for role in VIEWS}
    for archetype, rows in spec["families"].items():
        families = [row["id"] for row in rows if row["split"] == "train"]
        if len(families) != 4:
            raise ValueError(f"Expected four training families for {archetype}")
        for index, family in enumerate(families):
            role = "development" if index == 3 else "train"
            for view in VIEWS[role]:
                paths = (root / "frames").glob(f"{family}-{view}-*/frame.json")
                path = next(p for p in sorted(paths)
                            if p.parent.name.endswith(("morning", "afternoon", "noon")))
                receipt = path.read_bytes()
                record = json.loads(receipt)
                if (record["id"], record["family"], record["split"]) != (
                        path.parent.name, family, "train"):
                    raise ValueError(path)
                cohorts[role].append(dict(id=record["id"], family=family,
                                          frame_sha256=sha256(receipt).hexdigest()))
    out.mkdir(parents=True, exist_ok=False)
    for role, rows in cohorts.items():
        manifest = dict(role=role, producer_split="train", recipe_sha256=sha256(
            recipe.read_bytes()).hexdigest(), frames=rows)
        (out / f"{role}.json").write_text(json.dumps(manifest, indent=2) + "\n",
                                         encoding="utf-8")


def freeze_secondary(root, recipe, out):
    spec = json.loads(recipe.read_text(encoding="utf-8"))
    rows = []
    for group in spec["families"].values():
        for family in (row["id"] for row in group if row["split"] == "validation"):
            for view in VIEWS["development"]:
                paths = (root/"frames").glob(f"{family}-{view}-*/frame.json")
                path = next(p for p in sorted(paths)
                            if p.parent.name.endswith(("morning", "afternoon", "noon")))
                data = path.read_bytes()
                record = json.loads(data)
                if (record["id"], record["family"], record["split"]) != (
                        path.parent.name, family, "validation"):
                    raise ValueError(path)
                rows.append(dict(id=record["id"], family=family, frame_sha256=sha256(data).hexdigest()))
    out.mkdir(parents=True, exist_ok=True)
    with (out/"secondary.json").open("x", encoding="utf-8") as file:
        json.dump(dict(role="secondary", producer_split="validation",
                       recipe_sha256=sha256(recipe.read_bytes()).hexdigest(), frames=rows), file, indent=2)
        file.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "recipe", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--secondary", action="store_true")
    args = parser.parse_args()
    (freeze_secondary if args.secondary else freeze)(args.root, args.recipe, args.out)
