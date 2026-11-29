"""Grade existing phase choices under per-image count constraints using reference labels."""

import argparse
from collections import Counter
import json
from pathlib import Path

from training.dataset import digest


COUNT_FIELDS = ("own_id", "own", "correct_id", "correct", "extras")
POLICIES = {"positions_and_extras": ("correct",),
            "all_geometry_and_id_counts": ("correct", "correct_id", "own", "own_id")}


def choose(frame, required):
    baseline = frame["candidates"][0]
    if baseline["offset_thirds"] != [0, 0, 0] or not frame["no_op_matched"]:
        raise ValueError("Expected verified strongest-patch result first")
    eligible = [candidate for candidate in frame["candidates"]
                if candidate["extras"] <= baseline["extras"]
                and all(candidate[key] >= baseline[key] for key in required)]
    best = max(eligible, key=lambda c: tuple(c[key] for key in COUNT_FIELDS[:-1]) + (-c["extras"],))
    return dict(id=frame["id"], family=frame["family"], eligible=len(eligible),
                offset_thirds=best["offset_thirds"],
                delta={key: best[key] - baseline[key] for key in COUNT_FIELDS})


def analyze(phase_receipt):
    data = json.loads(phase_receipt.read_text(encoding="utf-8"))
    folds = {}
    for name, fold in data["folds"].items():
        outcomes = {}
        for policy, required in POLICIES.items():
            rows = [choose(frame, required) for frame in fold["frames"]]
            total = {key: sum(row["delta"][key] for row in rows) for key in COUNT_FIELDS}
            gains = Counter()
            for row in rows:
                gains[row["family"]] += row["delta"]["own_id"]
            outcomes[policy] = dict(required_nondecreasing_counts=required, extras_capped_per_frame=True,
                                    totals=total, own_id_gains_by_family=gains,
                                    improved_frames=sum(row["delta"]["own_id"] > 0 for row in rows), frames=rows)
        folds[name] = outcomes
    return dict(scope="Reference chooser over frozen finite phase options. Counts can be constrained, but equal or "
                      "higher counts do not imply that any specific previously correct neighbor survived.",
                source_receipt_sha256=digest(phase_receipt), script_sha256=digest(Path(__file__)), folds=folds)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase-receipt", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    contents = json.dumps(analyze(args.phase_receipt), indent=2, allow_nan=False)
    with args.out.open("x", encoding="utf-8") as output:
        output.write(contents + "\n")


if __name__ == "__main__":
    main()
