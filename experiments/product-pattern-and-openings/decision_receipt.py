"""Summarize completed local diagnostics with their source receipts."""

import argparse
from hashlib import sha256
import json
from pathlib import Path


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def snapshot(root, relative, *keys):
    path = root / relative
    data = json.loads(path.read_bytes())
    return dict(path=relative, sha256=digest(path), **{key: data[key] for key in keys})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--include-flat-confirmation", action="store_true")
    args = parser.parse_args()
    root = args.run
    cuda_path = "cuda-probe/full.json"
    cuda = snapshot(root, cuda_path, "gpu", "torch", "cpu_threads", "tf32", "timing", "scope", "input_hashes")
    rows = json.loads((root / cuda_path).read_bytes())["rows"]
    cuda.update(frames=len(rows), changed_coordinates=sum(row["changed_coordinates"] for row in rows),
                changed_ids=sum(row["changed_ids"] for row in rows),
                changed_evidence=sum(row["changed_evidence"] for row in rows),
                unchanged_adjacency=sum(row["adjacency_matches"] for row in rows),
                byte_equal_builds=sum(row["same_json"] for row in rows),
                max_confidence_difference=max(row["max_confidence_difference"] for row in rows))
    evidence = dict(
        run_id="product-pattern-and-openings-36",
        round_started_utc="2026-12-01T03:43:54Z",
        launch_cutoff_utc="2026-12-01T04:43:54Z",
        code_base="24b30ba050fc16e625d7ad338077670763c6093e",
        controls="Nonsealed development frames. Frozen RGB-derived source rankings precede label comparison.",
        cuda=cuda,
        multiface={name: dict(
            predictions=snapshot(root, f"multiface-chooser-{name}/source.json", "panel_sha256",
                                 "material_receipt_sha256", "chooser_receipt_sha256", "stage_seconds", "code_sha256"),
            scores=snapshot(root, f"multiface-chooser-{name}/scores.json", "summary"))
            for name in ("frontal", "angle", "lighting", "fresh")},
        geometry=dict(
            extra_breakdown=snapshot(root, "extra-breakdown.json", "groups"),
            anchored_chart=snapshot(root, "chart-snap-material/scores.json", "summary"),
            fresh_ruler=snapshot(root, "ruler/fresh-16/summary.json", "provenance", "groups"),
            active_frontal_scale=snapshot(root, "scale-combined/scores.json", "totals", "visible", "budget"),
            active_angle_scale=snapshot(root, "scale-combined-trigger-angle/scores.json", "totals", "visible", "budget"),
        ),
        flat_pattern_retrospective=snapshot(root, "flat-guard-retrospective/scores.json", "policy", "panel_sha256", "groups"),
    )
    if args.include_flat_confirmation:
        evidence["flat_pattern_confirmation"] = snapshot(root, "flat-guard-confirmation/scores.json", "policy",
                                                          "panel_sha256", "source_sha256", "reference_sha256", "groups", "frames")
    args.out.write_text(json.dumps(evidence, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
