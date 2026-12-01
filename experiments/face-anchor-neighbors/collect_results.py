"""Write the versionable experiment receipt from completed private runs."""

import argparse
from collections import Counter
from pathlib import Path

from run import read, write
from training.dataset import digest


RUNS = {"oracle": "oracle-final", "mixed": "mixed-final", "rgb_repeat": "source-01", "extent_bank": "bank-01"}


def top(rows, limit):
    valid = [row for row in rows if row["status"] == "valid"]
    return sorted(valid, key=lambda row: -row["rgb_score"])[:limit]


def qualified(rows):
    return {row["matched_face"] for row in rows if row.get("unique_qualified")}


def paired_oracle(grades):
    rows = []
    for frame in grades:
        if frame["availability"] != "eligible":
            continue
        observed = [row for row in frame["arms"]["archived_chart_observed"] if row.get("kept")]
        extrapolated = frame["arms"]["archived_chart_extrapolated"]
        exact = frame["arms"]["exact_unit_quad"]
        rows.append(dict(id=frame["id"], layout=frame["layout"], family=frame["family"], stratum=frame["stratum"],
                         targets=len(frame["targets"]), observed_count=len(observed),
                         observed_qualified=len(qualified(observed)),
                         extrapolated_top16_qualified=len(qualified(top(extrapolated, 16))),
                         exact_top16_qualified=len(qualified(top(exact, 16))),
                         exact_common_count_qualified=len(qualified(top(exact, len(observed))))))
    signs = {}
    for label, before, after in (
        ("exact_vs_extrapolated_top16", "extrapolated_top16_qualified", "exact_top16_qualified"),
        ("exact_vs_observed_common_count", "observed_qualified", "exact_common_count_qualified"),
    ):
        signs[label] = {}
        for stratum in ("all", "good", "undersized"):
            count = Counter()
            for row in rows:
                if stratum not in ("all", row["stratum"]):
                    continue
                change = row[after] - row[before]
                count["gains" if change > 0 else "losses" if change < 0 else "ties"] += 1
            signs[label][stratum] = dict(count)
    return dict(comparisons=signs, frames=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--private-root", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    results = {"project_base_revision": "cf6eaafdf383c1478138f012fddae04b6f40837f",
               "weights_trained": False, "sealed_frames_accessed": False,
               "material_archive_checkpoint_sha256": "be56fc5b7698c44c0f3e5329cb382dc513f45aa1ae8be92c106bfdb1a9709810",
               "decision": "retain the archived support gate and reject tested source-only anchor repair"}
    for key, name in RUNS.items():
        root = args.private_root / name
        summary = read(root / "summary.json")
        receipt_path = root / "source-receipt.json"
        files = [root / "summary.json", root / "grades.json"]
        if receipt_path.exists():
            files.append(receipt_path)
            source_receipt = read(receipt_path)
            summary["source_run"] = {name: source_receipt[name] for name in
                                     ("seconds", "device", "panel_sha256", "code_sha256", "label_access")}
            if "settings" in source_receipt:
                summary["source_run"]["settings"] = source_receipt["settings"]
        if key == "oracle":
            summary["paired"] = paired_oracle(read(root / "grades.json"))
        results[key] = dict(private_run=name, artifact_sha256={file.name: digest(file) for file in files}) | summary
    write(args.out, results)


if __name__ == "__main__":
    main()
