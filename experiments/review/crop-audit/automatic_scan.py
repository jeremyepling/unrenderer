"""Screen saved source chart cells selected without labels or review feedback."""

import argparse
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

from audit import area, corner_error, digest, inside, read, unit_coordinates
from training.dataset import frame


PER_FRAME = 8
THRESHOLDS = {
    "visible_coverage_below": 0.5,
    "projected_area_ratio_below": 0.5,
    "projected_area_ratio_above": 2.0,
    "normalized_corner_rms_above": 0.25,
    "exact_face_purity_below": 0.75,
}


def select(source, run):
    """Select the earliest row of each source cell, then sort cells by hash."""
    name = source["id"]
    rank_path = run / "source" / f"{name}.json.gz"
    sample_path = run / "source" / f"{name}.npz"
    if digest(rank_path) != source["source_rankings_sha256"]:
        raise ValueError(f"Saved source rankings changed for {name}")
    if digest(sample_path) != source["sample_coordinates_sha256"]:
        raise ValueError(f"Saved source samples changed for {name}")
    cells = {}
    with gzip.open(rank_path, "rt", encoding="utf-8") as rows:
        for index, line in enumerate(rows):
            record = json.loads(line)
            chart = record.get("chart")
            if chart is None:
                continue
            key = (chart["id"], *chart["uv"])
            cells.setdefault(key, (index, record["evidence_xy"]))

    def cell_hash(key):
        identity = json.dumps([name, key[0], list(key[1:])], separators=(",", ":"))
        return hashlib.sha256(identity.encode()).hexdigest()

    chosen = []
    for key in sorted(cells, key=lambda key: (cell_hash(key), key))[:PER_FRAME]:
        index, evidence_xy = cells[key]
        chosen.append({
            "source_index": index,
            "chart": key[0],
            "chart_cell": list(key[1:]),
            "source_anchor_xy": evidence_xy,
            "selection_sha256": cell_hash(key),
        })
    return len(cells), chosen, sample_path


def usable_quad(corners):
    if corners.shape != (4, 2) or not np.isfinite(corners).all():
        return False
    edges = np.roll(corners, -1, axis=0) - corners
    following = np.roll(edges, -1, axis=0)
    turns = edges[:, 0] * following[:, 1] - edges[:, 1] * following[:, 0]
    return bool((turns > 1e-8).all() or (turns < -1e-8).all())


def geometry(quad, projected, target):
    points = np.argwhere(target)[:, ::-1] + 0.5
    result = {}
    reasons = []
    if not usable_quad(quad):
        return result, ["invalid_source_quad"]
    result["visible_target_pixels_in_quad"] = int(inside(points, quad).sum())
    result["visible_target_pixels"] = len(points)
    result["visible_coverage"] = result["visible_target_pixels_in_quad"] / len(points)
    if not usable_quad(projected):
        return result, ["invalid_reference_quad"]
    result["area_ratio"] = float(area(quad) / area(projected))
    result["corner_rms"] = float(corner_error(quad, projected))
    try:
        uv = unit_coordinates(quad, projected)
        if np.isfinite(uv).all():
            result["quad_unit_corners"] = uv.round(6).tolist()
        else:
            reasons.append("invalid_unit_projection")
    except np.linalg.LinAlgError:
        reasons.append("invalid_unit_projection")
    return result, reasons


def flags_for(metrics):
    flags = []
    if metrics.get("visible_coverage", 1.0) < THRESHOLDS["visible_coverage_below"]:
        flags.append("low_visible_coverage")
    if (ratio := metrics.get("area_ratio")) is not None:
        if ratio < THRESHOLDS["projected_area_ratio_below"]:
            flags.append("small_projected_area")
        if ratio > THRESHOLDS["projected_area_ratio_above"]:
            flags.append("large_projected_area")
    if metrics.get("corner_rms", 0.0) > THRESHOLDS["normalized_corner_rms_above"]:
        flags.append("high_corner_rms")
    if metrics.get("exact_face_purity", 1.0) < THRESHOLDS["exact_face_purity_below"]:
        flags.append("low_exact_face_purity")
    return flags


def measure(cell, quad, samples, owners, anchor_map, faces):
    result = dict(cell)
    retained = samples[(samples >= 0).all(axis=1)]
    in_bounds = (retained < np.array(owners.shape[::-1])).all(axis=1)
    result.update(
        retained_samples=len(retained),
        nominal_samples=len(samples),
        out_of_bounds_samples=int((~in_bounds).sum()),
    )
    result["metrics"] = metrics = {}
    result["issues"] = issues = []
    if not len(retained):
        issues.append("zero_retained_samples")
    if not in_bounds.all():
        issues.append("out_of_bounds_samples")

    x, y = cell["source_anchor_xy"]
    if not (0 <= x < anchor_map.shape[1] and 0 <= y < anchor_map.shape[0]):
        issues.append("anchor_out_of_bounds")
    elif (face_id := int(anchor_map[y, x])) <= 0:
        issues.append("anchor_background")
    elif face_id not in faces:
        issues.append("anchor_face_missing")
    else:
        reference = faces[face_id]
        result["face_direction"] = reference["direction"]
        result["true_corners_visible"] = sum(reference["corner_visible"])
        target = owners == face_id
        projected = np.asarray(reference["corners_px"], dtype=float)
        projected_metrics, projected_issues = geometry(quad, projected, target)
        metrics.update(projected_metrics)
        issues.extend(projected_issues)
        if len(retained) and in_bounds.all():
            x, y = retained.T
            exact_count = int(target[y, x].sum())
            result["exact_face_samples"] = exact_count
            metrics["exact_face_purity"] = exact_count / len(retained)
            if exact_count == 0:
                issues.append("zero_exact_face_samples")

    result["flags"] = flags_for(metrics)
    result["metrics"] = {
        key: round(value, 6) if isinstance(value, float) else value
        for key, value in metrics.items()
    }
    return result


def frame_results(dataset, entry, cells, sample_path, build_path, expected_build_hash):
    if digest(build_path) != expected_build_hash:
        raise ValueError(f"Saved build changed for {entry['id']}")
    evidence_size = tuple(read(build_path)["evidence_size"])
    rgb, owners, _ = frame(dataset, entry, entry["split"])
    faces = {face["id"]: face for face in read(rgb.with_name("labels.json"))["faces"]}
    anchors = np.asarray(
        Image.fromarray(owners.astype(np.int32)).resize(evidence_size, Image.Resampling.NEAREST)
    )
    with np.load(sample_path, allow_pickle=False) as data:
        quads = data["quad"]
        samples = data["xy"]
    return [
        measure(cell, quads[cell["source_index"]], samples[cell["source_index"]],
                owners, anchors, faces)
        for cell in cells
    ]


def summarize(frames):
    cells = [cell for frame in frames for cell in frame["cells"]]
    metrics = Counter(key for cell in cells for key in cell["metrics"])
    return {
        "frames": len(frames),
        "selected_cells": len(cells),
        "distinct_cells_in_source_pool": sum(row["eligible_cells"] for row in frames),
        "cells_with_any_flag": sum(bool(cell["flags"]) for cell in cells),
        "cells_with_four_measures": sum(
            {"visible_coverage", "area_ratio", "corner_rms", "exact_face_purity"} <= cell["metrics"].keys()
            for cell in cells
        ),
        "flags": dict(sorted(Counter(flag for cell in cells for flag in cell["flags"]).items())),
        "issues": dict(sorted(Counter(issue for cell in cells for issue in cell["issues"]).items())),
        "metric_denominators": dict(sorted(metrics.items())),
        "anchored_faces_with_fewer_than_four_visible_corners": sum(
            cell.get("true_corners_visible", 4) < 4 for cell in cells
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--panel", required=True, type=Path)
    parser.add_argument("--builds", type=Path, help="Override the frozen build archive path")
    args = parser.parse_args()
    receipt_path = args.run / "source-receipt.json"
    receipt = read(receipt_path)
    panel_hash = digest(args.panel)
    if receipt["label_access"] or not receipt["complete"] or panel_hash != receipt["panel_sha256"]:
        raise ValueError("Expected the complete source-only run and its original geometry panel")
    entries = {entry["id"]: entry for entry in read(args.panel)["frames"]}
    sources = {source["id"]: source for source in receipt["frames"]}
    if len(entries) != 36 or sources.keys() != entries.keys():
        raise ValueError("Expected the original 36-frame source panel")
    if any(entry["split"] not in {"train", "validation"} for entry in entries.values()):
        raise ValueError("Expected only development frames")

    selection = {name: select(sources[name], args.run) for name in sorted(entries)}
    builds = args.builds or Path(receipt["paths"]["builds"])
    frames = []
    for name, (eligible, cells, sample_path) in selection.items():
        entry = entries[name]
        source = sources[name]
        results = frame_results(args.dataset, entry, cells, sample_path, builds / f"{name}.json",
                                source["adjacency_build_sha256"])
        frames.append({
            "id": name,
            "split": entry["split"],
            "input_hashes": {
                "frame_receipt": entry["frame_sha256"],
                "projected_face_labels": entry["files"]["labels.json"],
                "native_owner_map": entry["files"]["labels.npz"],
                "source_rankings": source["source_rankings_sha256"],
                "source_samples": source["sample_coordinates_sha256"],
                "source_build": source["adjacency_build_sha256"],
            },
            "eligible_cells": eligible,
            "cells": results,
        })

    print(json.dumps({
        "source_receipt_sha256": digest(receipt_path),
        "geometry_panel_sha256": panel_hash,
        "charts_per_frame": PER_FRAME,
        "thresholds": THRESHOLDS,
        "summary": summarize(frames),
        "frames": frames,
    }, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
