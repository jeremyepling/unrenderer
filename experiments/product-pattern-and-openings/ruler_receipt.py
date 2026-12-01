"""Collect compact ruler run scores, decisions and artifact digests."""

import argparse
import json
from pathlib import Path
from statistics import median

from training.dataset import digest


def read(path):
    return json.loads(path.read_bytes())


def run_entry(root, run):
    folder = root / run
    score_path = folder / "scores.json"
    data = read(score_path)
    phase = [chart for frame in data["frames"] for chart in frame["charts"]
             if chart["fit"] == "verified" and chart["incumbent"]["phase_owner_count"] >= 6]
    old = [chart["incumbent"]["phase_error_blocks"] for chart in phase]
    new = [chart["effective"]["phase_error_blocks"] for chart in phase]
    phases = dict(charts=len(phase), median_original=median(old) if old else None, median_pattern=median(new) if new else None,
                  improved=sum(a > b for a, b in zip(old, new, strict=True)), worsened=sum(a < b for a, b in zip(old, new, strict=True)))
    local_frames = [dict(id=row["id"], family_in_fit=row["fit_seen"], decision=row["local"],
                         ordinary={arm: scores for arm, scores in row["placement"]["ordinary"].items() if arm in
                                   ("wide_multiplier", "abstention_global_multiplier", "abstention_local_multiplier")})
                    for row in data["frames"] if row["local"] and "chart" in row["local"]]
    return dict(run=run, scores_sha256=digest(score_path), summary_sha256=digest(folder / "summary.json"),
                provenance=data["provenance"], source_seconds=data["source_seconds"], score_seconds=data["score_seconds"],
                frames=[row["id"] for row in data["frames"]], phase=phases, groups=data["groups"], local_frames=local_frames)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--conditional", action="store_true")
    parser.add_argument("--native24", action="store_true")
    args = parser.parse_args()
    runs = [".", "local", "local-transfer"]
    if args.conditional:
        runs.append("conditional")
    if args.native24:
        runs.append("native24")
    tiles = {path.relative_to(args.root).as_posix(): digest(path)
             for run in runs for path in sorted((args.root / run / "tiles").glob("*.jpg"))}
    receipt = dict(runs=[run_entry(args.root, run) for run in runs], tiles=tiles)
    args.out.write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
