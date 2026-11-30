"""Reference diagnostic for the metric pitches of the exact emitted Front100 charts."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from evaluation import front100_pretrained_transfer as transfer
from evaluation.calibrated_depth_pilot import CAMERA_SHA256, check_hash
from evaluation.calibrated_depth_support import CALIBRATION_SHA256, read_frozen_calibration
from evaluation.front100_camera_ruler import SNAPSHOT_SHA256, chart_receipt, read_chart
from evaluation.texture_metric_scale import chart_convention, chart_intercept, textured_witnesses
from training.dataset import digest


NORMAL_COSINE = 0.90
MAX_ALIAS_RELATIVE_ERROR = 0.08
MIN_ALIAS_OWNERS = 6
MIN_DOMINANT_PLANE_FRACTION = 0.60
HARMONIC_FACTORS = (0.25, 1 / 3, 0.5, 1.0, 2.0, 3.0, 4.0)
FULL_BLOCK_LABEL_SCHEMA = "visible-block-labels/v1"


def project_chart(chart, intrinsic):
    """Freeze native nonfallback source cells and their unmodified chart depths before reference scoring."""
    h = np.asarray(chart.get("H"), dtype=np.float64)
    outward = np.asarray(chart.get("normal_camera"), dtype=np.float64)
    if h.shape != (3, 3) or outward.shape != (3,) or not (np.isfinite(h).all() and np.isfinite(outward).all()):
        return None
    matrix = np.linalg.solve(intrinsic, h)
    lengths = np.linalg.norm(matrix[:, :2], axis=0)
    norm = np.linalg.norm(outward)
    if min(lengths) < 1e-10 or norm < 1e-10:
        return None
    outward = outward / norm
    axes = matrix[:, :2] / lengths
    uv = [(cell["u"], cell["v"]) for cell in chart["cells"] if not cell.get("fallback")]
    if not uv:
        return None
    coordinate = np.column_stack((np.asarray(uv) + 0.5, np.ones(len(uv))))
    homogeneous = coordinate @ h.T
    sign = np.sign(np.median(homogeneous[:, 2]))
    face = (coordinate @ matrix.T) * sign / lengths.mean()
    with np.errstate(divide="ignore", invalid="ignore"):
        pixels = homogeneous[:, :2] / homogeneous[:, 2:]
    center_depth = face[:, 2] - 0.5 * outward[2]
    eligible = (np.isfinite(pixels).all(1) & np.isfinite(center_depth) & (face[:, 2] > 0)
                & (center_depth > 0) & (face @ outward < 0))
    trusted = set(textured_witnesses(chart))
    rows = [(pixel, float(z), float(center), uv[index] in trusted)
            for index, (pixel, z, center) in enumerate(zip(pixels, face[:, 2], center_depth, strict=True))
            if eligible[index]]
    quality = dict(length_ratio=float(max(lengths) / min(lengths)),
                   absolute_tangent_cosine=float(abs(axes[:, 0] @ axes[:, 1])))
    return outward, rows, quality


def reference_geometry(camera, labels):
    # The verified Front100 full/noon producer emits unit-cube faces under this schema.
    if labels.get("schema") != FULL_BLOCK_LABEL_SCHEMA:
        raise ValueError("Chart validation requires the Front100 full-cube label schema")
    eye = np.asarray(camera["eye_world"], dtype=np.float64)
    rotation = np.asarray(camera["world_to_camera_rotation"], dtype=np.float64)
    inverse_intrinsic = np.linalg.inv(camera["K"])
    faces = {}
    for face in labels["faces"]:
        normal = np.asarray(face["normal_world"], dtype=np.float64)
        corner = np.asarray(face["corners_world"][0], dtype=np.float64)
        plane = (tuple(normal.tolist()), round(float(corner @ normal), 6))
        camera_normal = rotation @ normal
        camera_corner = rotation @ (corner - eye)
        faces[face["id"]] = (plane, camera_normal, float(camera_normal @ camera_corner))
    return eye, rotation[2], inverse_intrinsic, faces


def observe(projected, owners, visible, geometry):
    eye, forward, inverse_intrinsic, faces = geometry
    outward, rows, _ = projected
    counts = Counter(in_front_and_source_facing=len(rows))
    observations = []
    for pixel, chart_face, chart_center, trusted in rows:
        x, y = np.floor(pixel).astype(np.int64)
        if not (0 <= y < owners.shape[0] and 0 <= x < owners.shape[1]):
            continue
        counts["in_bounds"] += 1
        first = int(owners[y, x])
        if first not in visible:
            continue
        counts["photographed"] += 1
        block = visible[first]
        plane, reference_normal, signed_plane_distance = faces[first]
        if outward @ reference_normal < NORMAL_COSINE:
            counts["normal_mismatch"] += 1
            continue
        ray = inverse_intrinsic @ np.r_[pixel, 1.0]
        denominator = float(ray @ reference_normal)
        if abs(denominator) < 1e-10:
            continue
        reference_face = signed_plane_distance / denominator
        reference_center = (np.asarray(block["xyz_world"]) + 0.5 - eye) @ forward
        if not (np.isfinite(reference_face) and reference_face > 0 and reference_center > 0):
            continue
        counts["same_signed_cube_face"] += 1
        observations.append((block["id"], plane, chart_center - reference_center, chart_face / reference_face, trusted))
    return counts, observations


def per_owner(observations):
    owners = defaultdict(list)
    for owner, _, center_error, ratio, _ in observations:
        owners[owner].append((center_error, ratio))
    return np.asarray([np.median(values, axis=0) for values in owners.values()], dtype=np.float64).reshape(-1, 2)


def summarize_values(values):
    if not len(values):
        return dict(owners=0, within_half_block=0, median_absolute_center_error_blocks=None,
                    signed_median_center_error_blocks=None, median_face_depth_ratio=None)
    errors, ratios = values.T
    return dict(owners=len(values), within_half_block=int((np.abs(errors) <= 0.5).sum()),
                median_absolute_center_error_blocks=float(np.median(np.abs(errors))),
                signed_median_center_error_blocks=float(np.median(errors)), median_face_depth_ratio=float(np.median(ratios)))


def classify(observations):
    by_plane = defaultdict(list)
    for row in observations:
        by_plane[row[1]].append(row)
    all_values = per_owner(observations)
    dominant = max(by_plane, key=lambda plane: (len({row[0] for row in by_plane[plane]}), plane)) if by_plane else None
    dominant_values = per_owner(by_plane[dominant]) if dominant is not None else per_owner([])
    sufficient = (len(dominant_values) >= MIN_ALIAS_OWNERS
                  and len(dominant_values) >= MIN_DOMINANT_PLANE_FRACTION * len(all_values))
    harmonic = None
    ratio_mad = None
    if sufficient:
        ratios = dominant_values[:, 1]
        median = float(np.median(ratios))
        ratio_mad = float(np.median(np.abs(ratios / median - 1)))
        closest = min(HARMONIC_FACTORS, key=lambda value: abs(np.log(median / value)))
        if abs(median / closest - 1) <= MAX_ALIAS_RELATIVE_ERROR and ratio_mad <= MAX_ALIAS_RELATIVE_ERROR:
            harmonic = closest
    return dict(all_signed_face_owners=summarize_values(all_values), dominant_plane=summarize_values(dominant_values),
                dominant_plane_fraction=len(dominant_values) / len(all_values) if len(all_values) else None,
                dominant_plane_ratio_relative_mad=ratio_mad, harmonic_signature=harmonic)


def run(args):
    start = perf_counter()
    torch.set_num_threads(1)
    check_hash(args.snapshot, SNAPSHOT_SHA256)
    fixture = args.fixture_root / "frames" / transfer.DATASET
    entries, release = transfer.read_snapshot(fixture, args.snapshot)
    fields_path = args.cache / "receipt.json"
    cache = transfer.read(fields_path)
    transfer.require_cache_provenance(cache, args.snapshot)
    fields = transfer.unique_rows(cache["frames"])
    if fields.keys() != {entry["id"] for entry in entries}:
        raise ValueError("Pinned source field cache does not cover the exact panel")
    chart_rows = chart_receipt(args.charts, entries)
    chart_receipt_hash = digest(args.charts / "receipt.json")
    check_hash(args.camera_run / "camera.pt", CAMERA_SHA256)
    saved = torch.load(args.camera_run / "camera.pt", weights_only=True, map_location="cpu")
    intrinsic = np.asarray(saved["intrinsic"], dtype=np.float64)
    fit, _, _ = read_frozen_calibration(args.camera_run / "calibrated-depth.json")
    slope = fit["global_affine"][0]
    deployed = None
    if args.ruler_scores is not None:
        prior = transfer.read(args.ruler_scores)
        expected = dict(snapshot=SNAPSHOT_SHA256, cache_receipt=digest(fields_path), camera=CAMERA_SHA256,
                        calibration=CALIBRATION_SHA256, chart_receipt=chart_receipt_hash)
        if any(prior["provenance"].get(key) != value for key, value in expected.items()):
            raise ValueError("Optional ruler score receipt uses different source artifacts")
        deployed = transfer.unique_rows(prior["frames"])
        if deployed.keys() != fields.keys():
            raise ValueError("Optional ruler score receipt omits frozen views")

    rows = []
    chart_status = defaultdict(Counter)
    for entry in entries:
        name = entry["id"]
        _, _, raw = transfer.load_source(fixture, args.cache, entry, fields[name])
        packet = read_chart(args.charts, entry, chart_rows)
        chart_convention(packet, entry["files"]["rgb.png"])
        chart_sources = [(chart_intercept(chart, raw.astype(np.float32, copy=False), intrinsic, slope)[0],
                          project_chart(chart, intrinsic)) for chart in packet["charts"]]
        decision = None
        if deployed is not None:
            frozen = deployed[name]["ruler"]
            if [item[0] for item in chart_sources] != frozen["charts"]:
                raise ValueError(f"Chart-level decisions differ from the frozen ruler score: {name}")
            decision = dict(applied=frozen["applied"], reason=frozen["reason"], eligible_chart_ids=frozen["eligible_chart_ids"])

        # Everything offered by the source charts and the independent source gating is now fixed.
        folder = fixture / name
        owners, visible, _, _, _ = transfer.load_reference(folder, entry, release[name], intrinsic)
        labels = transfer.read(folder / "labels.json")
        geometry = reference_geometry(labels["camera"], labels)
        chart_rows_scored = []
        for source, projected in chart_sources:
            counts, observed = observe(projected, owners, visible, geometry) if projected is not None else (Counter(), [])
            all_faces = classify(observed)
            trusted_only = classify([row for row in observed if row[4]])
            metrics = trusted_only["dominant_plane"]
            good = (trusted_only["harmonic_signature"] == 1.0
                    and metrics["median_absolute_center_error_blocks"] <= 0.5)
            applied_from_chart = bool(decision and decision["applied"] and source["id"] in decision["eligible_chart_ids"])
            status = "chart_eligible" if source["reason"] == "eligible" else "chart_rejected"
            for key in ("all", status, "frame_abstention" if decision and not decision["applied"] else None):
                if key is not None:
                    chart_status[key].update(charts=1, good_textured_metric_measurement=int(good),
                                             evaluated_textured_charts=int(bool(metrics["owners"])))
                    hint = trusted_only["harmonic_signature"]
                    if hint is not None:
                        chart_status[key][f"ratio_{hint:g}"] += 1
            chart_rows_scored.append(dict(source=source, source_projection=projected[2] if projected is not None else None,
                                          source_used_by_ruler=applied_from_chart if decision is not None else None,
                                          counts=dict(counts), emitted_nonfallback=all_faces, strong_texture_only=trusted_only,
                                          good_textured_metric_measurement=good))
        rows.append(dict(id=name, family=entry["family"], split=entry["split"], source_ruler=decision,
                         charts_sha256=chart_rows[name]["charts_sha256"], charts=chart_rows_scored))
        print(f"{name}: scored {len(chart_rows_scored)} source charts", flush=True)
    return dict(scope="Reference diagnostic only. Score final source-generated chart pitches where the emitted center "
                "pixel photographs a full-cube face with compatible signed normal. A chart cell supports an image "
                "owner even when a later world build would place it elsewhere. No hidden, absent, or suppressed proposals.",
                harmonic_rule="On the dominant compatible physical plane, compare chart face Z and exact labelled plane "
                "intersection at the same ray. Take a median per owner before the chart median. Flag ratios near "
                "prespecified harmonics only with concentrated ratios and sufficient coverage. These are signatures; "
                "the chart is never adjusted or replaced using reference data.",
                order="Chart candidates and source gate reasons are determined before loading any labels. The "
                "optional factorial receipt reports its already-frozen frame-level acceptance decisions.",
                config=dict(normal_cosine=NORMAL_COSINE, min_alias_owners=MIN_ALIAS_OWNERS,
                            min_dominant_plane_fraction=MIN_DOMINANT_PLANE_FRACTION,
                            max_alias_relative_error=MAX_ALIAS_RELATIVE_ERROR, ratios=HARMONIC_FACTORS),
                provenance=dict(snapshot=SNAPSHOT_SHA256, chart_receipt=chart_receipt_hash, camera=CAMERA_SHA256,
                                calibration=CALIBRATION_SHA256, cache_receipt=digest(fields_path), evaluator=digest(Path(__file__)),
                                ruler_scores=digest(args.ruler_scores) if args.ruler_scores is not None else None),
                chart_counts=chart_status, frames=rows, elapsed_seconds=perf_counter() - start)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("fixture-root", "snapshot", "cache", "charts", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--ruler-scores", type=Path)
    parser.add_argument("--camera-run", type=Path, default=Path("runs/camera-pilot"))
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Use a fresh output path")
    result = run(args)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2, allow_nan=False)
        handle.write("\n")


if __name__ == "__main__":
    main()
