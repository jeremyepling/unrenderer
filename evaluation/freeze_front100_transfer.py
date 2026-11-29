"""Select a prospective nonsealed Front 100 transfer panel without reading captures."""

import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path


RELEASE_SHA256 = "f3e416acdbd6e0fa171260997fcdf62a86bc0c42c001d3a16d13e3f0e3c01187"
SALT = b"unrenderer-front100-transfer-v1\x00"
PER_FAMILY = 2
PRIOR_TARGETED_PILOT = frozenset({
    "front-008-observatory-full-noon", "front-034-bell-tower-full-noon",
    "front-049-viaduct-full-noon", "front-066-gabled-hall-full-noon",
    "front-100-sawtooth-full-noon", "front-040-water-tower-full-noon",
    "front-054-water-tower-full-noon", "front-081-crane-full-noon",
})


def freeze(path):
    data = path.read_bytes()
    if sha256(data).hexdigest() != RELEASE_SHA256:
        raise ValueError("Expected the pinned Front 100 v1 release manifest")
    release = json.loads(data)
    grouped = defaultdict(list)
    for row in release["frames"]:
        if (row["split"] in ("train", "validation") and row["id"].endswith("-full-noon")
                and row["id"] not in PRIOR_TARGETED_PILOT):
            grouped[row["split"], row["family"]].append(row)
    if len(grouped) != 12 or min(map(len, grouped.values())) < PER_FAMILY:
        raise ValueError("Expected 12 source families with two eligible captures each")

    selected = []
    for group in sorted(grouped):
        rows = sorted(grouped[group], key=lambda row: sha256(SALT + row["id"].encode("utf-8")).digest())
        selected.extend({key: row[key] for key in ("id", "family", "split", "files")} for row in rows[:PER_FAMILY])
    if len({row["id"] for row in selected}) != 24:
        raise ValueError("Expected 24 distinct captures")
    return dict(dataset=release["dataset"], release_manifest_sha256=RELEASE_SHA256,
                selection="Two lowest salted SHA-256 frame IDs per archive train or validation family. Full-block "
                          "noon only. Exclude the eight nonsealed views from the targeted Front 100 pretrained pilot.",
                hash_salt="unrenderer-front100-transfer-v1 followed by a zero byte",
                excluded_targeted_pilot=sorted(PRIOR_TARGETED_PILOT), frames=selected)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release-manifest", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    snapshot = freeze(args.release_manifest)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as output:
        json.dump(snapshot, output, indent=2)
        output.write("\n")


if __name__ == "__main__":
    main()
