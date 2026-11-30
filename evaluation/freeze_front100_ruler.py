"""Choose two unseen layouts per nonsealed Front 100 archive family."""

import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path

from evaluation.freeze_front100_transfer import PRIOR_TARGETED_PILOT, RELEASE_SHA256


PRIOR_PANEL_SHA256 = "a7bc4619662c12dcf9053ac09bafaaa83edd24cec715b952ea04f8b2f38ad55a"
SALT = b"unrenderer-front100-texture-ruler-v1\x00"


def freeze(release_path, prior_path):
    release_bytes, prior_bytes = release_path.read_bytes(), prior_path.read_bytes()
    if sha256(release_bytes).hexdigest() != RELEASE_SHA256 or sha256(prior_bytes).hexdigest() != PRIOR_PANEL_SHA256:
        raise ValueError("Expected the pinned archive and previous Front 100 panel")
    release, prior = json.loads(release_bytes), json.loads(prior_bytes)
    rows = [row for row in release["frames"] if row["split"] in ("train", "validation")]
    layouts = {row["id"]: row["layout"] for row in rows}
    excluded = {layouts[row["id"]] for row in prior["frames"]} | {layouts[frame] for frame in PRIOR_TARGETED_PILOT}
    groups = defaultdict(list)
    for row in rows:
        if row["condition"] == "full" and row["lighting"] == "noon" and row["layout"] not in excluded:
            groups[row["split"], row["family"]].append(row)
    if len(groups) != 12 or any(len(group) < 2 for group in groups.values()):
        raise ValueError("Expected 12 families with two new layouts each")
    selected = []
    for key in sorted(groups):
        ordered = sorted(groups[key], key=lambda row: sha256(SALT + row["id"].encode()).digest())
        selected.extend({key: row[key] for key in ("id", "family", "split", "files")} for row in ordered[:2])
    return dict(dataset=release["dataset"], release_manifest_sha256=RELEASE_SHA256,
                excluded_panel_sha256=PRIOR_PANEL_SHA256, excluded_layouts=sorted(excluded),
                selection="Two lowest salted SHA-256 frame IDs per archive train or validation family. "
                          "Full-block noon only. Exclude all layouts in the earlier transfer and targeted pilot.",
                hash_salt="unrenderer-front100-texture-ruler-v1 followed by a zero byte", frames=selected)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("release-manifest", "prior-snapshot", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    snapshot = freeze(args.release_manifest, args.prior_snapshot)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as output:
        json.dump(snapshot, output, indent=2)
        output.write("\n")


if __name__ == "__main__":
    main()
