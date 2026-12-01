"""Freeze source and geometry hashes needed to replay material policies on a transfer panel."""

import argparse
from pathlib import Path

from material_track import check, read, write
from evaluation.camera_relative_pilot import TRAIN_SHA256
from training.dataset import digest


FIT = Path("C:/code/minecraft/unrenderer-worktrees/specialist-evidence/datasets/camera-relative/train.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panel_run", type=Path)
    parser.add_argument("selector_receipt", type=Path)
    parser.add_argument("--fit", type=Path, default=FIT)
    args = parser.parse_args()
    check(args.fit, TRAIN_SHA256)
    fit_families = {row["family"] for row in read(args.fit)["frames"]}
    snapshot = args.panel_run / "panel.json"
    packet = read(snapshot)
    entries = packet["frames"]
    if packet.get("fit_snapshot_sha256") != TRAIN_SHA256 or {row["family"] for row in entries} & fit_families:
        raise ValueError("Transfer must use only families disjoint from the frozen model fit")
    chart_receipt = args.panel_run / "charts" / "receipt.json"
    chart = read(chart_receipt)
    if not chart["complete"] or chart["snapshot_sha256"] != digest(snapshot):
        raise ValueError("Transfer chart cache must match the transfer panel")
    cached = {row["id"]: row for row in chart["frames"]}
    if cached.keys() != {row["id"] for row in entries}:
        raise ValueError("Transfer chart cache frame membership differs")
    rows = []
    for entry in entries:
        name = entry["id"]
        build = args.panel_run / "builds" / "adjacency" / (name + ".json")
        rows.append(dict(**cached[name], arms=dict(adjacency=dict(sha256=digest(build)))))
    if args.selector_receipt.exists():
        raise ValueError("Use a fresh transfer material manifest")
    write(args.selector_receipt, dict(complete=True, panel_sha256=digest(snapshot),
                                     charts_sha256=digest(chart_receipt), fit_sha256=TRAIN_SHA256,
                                     frames=rows))


if __name__ == "__main__":
    main()
