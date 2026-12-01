"""Replay existing crop metrics for overlap review cases; labels are evaluation-only."""

import argparse
import json
from pathlib import Path

import audit


CASES = (
    "open-belfry-01-v1-p0-near-frontal-noon",
    "staggered-windows-03-v1-p0-near-frontal-noon",
    "recessed-loggia-13-v0-p0-near-frontal-noon",
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--panel", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    receipt_path = args.run / "source-receipt.json"
    receipt = audit.read(receipt_path)
    if receipt["label_access"] or not receipt["complete"]:
        raise ValueError("Expected completed source-only predictions")
    if audit.digest(args.panel) != receipt["panel_sha256"]:
        raise ValueError("Panel differs from original source receipt")
    manifest_path = Path(__file__).parents[1] / "rounds/texture-ruler-and-openings/review.json"
    examples_path = args.run / "material-panels/examples.json"
    examples = {row["frame"]: row for row in audit.read(examples_path)["examples"]}
    entries = {row["id"]: row for row in audit.read(args.panel)["frames"]}
    cases = {row["id"]: row for row in audit.read(manifest_path)["cases"]}
    rows = []
    for name in CASES:
        if name not in examples:
            rows.append(dict(case=name, status="unavailable", reason="No matching crop in this run; no substitution."))
            continue
        row = audit.audit(examples[name], entries[name], cases[name], receipt, args.dataset, args.run)
        face, block, retained = (row[key] for key in ("exact_face_samples", "exact_block_samples", "retained_samples"))
        assert 0 <= face <= block <= retained <= row["nominal_samples"]
        row["sample_accounting"] = {
            "target_face": face,
            "same_block_other_face": block - face,
            "not_target_block_including_background": retained - block,
            "excluded_not_scored": row["nominal_samples"] - retained,
        }
        assert sum(row["sample_accounting"].values()) == row["nominal_samples"]
        rows.append(dict(case=name, status="audited", metrics=row))
    result = {
        "scope": "Two matched development crop audits; no new predictions, repair or training. Third case unavailable in this archive.",
        "hashes": {
            "source_receipt": audit.digest(receipt_path),
            "examples": audit.digest(examples_path),
            "panel": audit.digest(args.panel),
            "review_manifest": audit.digest(manifest_path),
            "audit_code": audit.digest(Path(audit.__file__)),
            "wrapper_code": audit.digest(Path(__file__)),
        },
        "cases": rows,
    }
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps([{key: row[key] for key in ("case", "status")} for row in rows]))


if __name__ == "__main__":
    main()
