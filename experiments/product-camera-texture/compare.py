"""Write compact per-frame natural-count comparisons for review and rendering."""
import argparse
import json
from pathlib import Path


def metrics(row):
    keys = ("correct", "correct_id", "missing", "extras", "own", "own_id", "registration")
    return {key: row[key] for key in keys}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scores", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    data = json.loads(args.scores.read_bytes())
    baseline = {row["id"]: row for row in data["native_rgb_frames"]}
    rows = []
    for record in data["frames"]:
        arms = record["scores"]["ordinary"]
        rows.append(dict(id=record["id"], family=record["family"], fit_seen=record["fit_family_overlap"],
                         frame_sha256=record["frame_sha256"], rgb=metrics(baseline[record["id"]]),
                         affine=metrics(arms["wide_affine"]), intercept=metrics(arms["wide_ruler"]), challenger=metrics(arms["wide_multiplier"]),
                         texture_used=record["ruler"]["applied"],reason=record["ruler"]["reason"]))
    args.out.write_text(json.dumps(rows, indent=2)+"\n", encoding="utf-8")


if __name__=="__main__":
    main()
