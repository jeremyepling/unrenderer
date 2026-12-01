"""Materialize frozen source rankings as inspectable fixed-coordinate typed builds."""

import argparse
from collections import Counter
import gzip
import json
from pathlib import Path

from material_grade import rankings
from material_track import OUT, check, read, write

from training.dataset import digest


POLICIES = (
    "legacy_rgb_closed",
    "full_closed_rgb_common",
    "full_closed_pattern_then_chroma",
    "full_rgb_common_else_legacy",
    "full_pattern_then_chroma_else_legacy",
)


def export(run, destination):
    source_path = run / "source-receipt.json"
    source = read(source_path)
    if not source["complete"] or source["smoke_prefix"] is not None or source["label_access"]:
        raise ValueError("Fixed exports require complete original frozen source rankings")
    destination.mkdir(parents=True, exist_ok=False)
    for arm in POLICIES:
        (destination / arm).mkdir()
    rows = []
    for row in source["frames"]:
        name = row["id"]
        base_path = Path(source["paths"]["builds"]) / (name + ".json")
        check(base_path, row["adjacency_build_sha256"])
        base = read(base_path)
        path = run / "source" / f"{name}.json.gz"
        check(path, row["source_rankings_sha256"])
        output = {arm: [] for arm in POLICIES}
        changed = Counter()
        with gzip.open(path, "rt", encoding="utf-8") as stream:
            for original, ranked in zip(base["blocks"], map(json.loads, stream), strict=True):
                if (original["xyz"], original["evidence_xy"], original["block_id"]) != (
                        ranked["xyz"], ranked["evidence_xy"], ranked["learned"][0]):
                    raise ValueError(f"Fixed source ranking and build disagree for {name}")
                variants, _ = rankings(ranked)
                for arm in POLICIES:
                    block = dict(original, block_id=variants[arm][0])
                    changed[arm] += block["block_id"] != original["block_id"]
                    # Preserve the geometry winner's archived score for position provenance.
                    output[arm].append(block)
        arms = {}
        for arm, blocks in output.items():
            target = destination / arm / (name + ".json")
            target.write_text(json.dumps(dict(base, blocks=blocks), separators=(",", ":"),
                                         allow_nan=False) + "\n", encoding="utf-8", newline="\n")
            arms[arm] = dict(sha256=digest(target), retagged=changed[arm], outputs=len(blocks))
        rows.append(dict(id=name, frozen_build_sha256=row["adjacency_build_sha256"], arms=arms))
    write(destination / "export-receipt.json", dict(
        source_ranks_sha256=digest(source_path), code_sha256=digest(Path(__file__)), label_access=False,
        policy="Fixed blocks and source patch coordinates. Block IDs reflect the declared source material policy. "
               "material_score is the original learned winner's score used by geometry selection.", frames=rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=OUT)
    parser.add_argument("--out", type=Path, default=OUT / "typed-builds")
    args = parser.parse_args()
    export(args.run, args.out)


if __name__ == "__main__":
    main()
