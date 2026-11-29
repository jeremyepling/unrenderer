"""Choose two deterministic daytime views per nonsealed family."""
import argparse
from hashlib import sha256
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    for arg in ("recipe", "root", "out"):
        parser.add_argument("--" + arg, type=Path, required=True)
    args = parser.parse_args()
    families = json.loads(args.recipe.read_text())["families"]
    cohorts = {"train": [], "validation": []}
    for group in families.values():
        for family in group:
            split = family["split"]
            if split not in cohorts:
                continue
            name = family["id"]
            for suffix in ("03-v0-p0-near-frontal", "12-v1-p1-left"):
                matches = sorted((args.root / "frames").glob(f"{name}-{suffix}-*/frame.json"))
                receipt = next(p for p in matches if p.parent.name.endswith(("morning", "afternoon", "noon")))
                record = json.loads(receipt.read_text())
                if (record["family"], record["split"]) != (name, split):
                    raise ValueError(receipt)
                cohorts[split].append(dict(id=record["id"], family=name,
                                           frame_sha256=sha256(receipt.read_bytes()).hexdigest()))
    args.out.mkdir(parents=True, exist_ok=False)
    for split, entries in cohorts.items():
        (args.out / f"{split}.json").write_text(json.dumps({"frames": entries}, indent=2) + "\n")


if __name__ == "__main__":
    main()
