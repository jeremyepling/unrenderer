"""Audit metric forward depth from frozen V1 image charts on exact matched owners."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
from PIL import Image
import torch

from evaluation.calibrated_depth_pilot import CAMERA_SHA256, V1_MODEL_SHA256, check_hash
from evaluation.calibrated_depth_support import CALIBRATION_SHA256
from evaluation.camera_relative_pilot import DEVELOPMENT_SHA256, TRAIN_SHA256, cohort
import training
from training.dataset import digest, frame


V1_REVISION = "fb1c5e76d3ac0a51cbe00b277de9b51a19db17e9"
SCORES_SHA256 = "2714a48a1fd3965129b0429fb2e1707f720e873a7b79979e4238ab1410a3f706"
OWNERSHIP_SHA256 = "f33b93940f9ea1c7e4bf2b2716a559d063884817fe021b0aac3a37a345af1091"
CHART_UNITS = "Integer lower-left cell corner (u,v), u right and v up. H maps corners to source pixels."
METHODS = ("chart_face_depth", "chart_center_depth", "calibrated_global_depth")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def projective_camera(h, intrinsic, uv, outward):
    coordinate = np.r_[np.asarray(uv) + 0.5, 1.0]
    h = np.asarray(h, dtype=np.float64)
    pixel = h @ coordinate
    metric = np.linalg.solve(intrinsic, h)
    lengths = np.linalg.norm(metric[:, :2], axis=0)
    if not np.isfinite(metric).all() or min(lengths) < 1e-10 or abs(pixel[2]) < 1e-10:
        raise ValueError("Degenerate chart homography")
    face = (metric @ coordinate) * (np.sign(pixel[2]) / lengths.mean())
    outward = np.asarray(outward, dtype=np.float64)
    outward /= np.linalg.norm(outward)
    if outward @ face >= 0:
        raise ValueError("Exported V1 chart normal does not face the source camera")
    center = face - 0.5 * outward
    if not np.isfinite(center).all() or center[2] <= 0:
        raise ValueError("Invalid chart center depth")
    return (pixel[:2] / pixel[2], face, center,
            float(max(lengths) / min(lengths)), float(abs(metric[:, 0] @ metric[:, 1]) / np.prod(lengths)))


def synthetic_check(intrinsic):
    angle = np.deg2rad(31.)
    u = np.array([np.cos(angle), 0, np.sin(angle)])
    v = np.array([0, -1., 0])
    outward = np.cross(u, v)
    origin = np.array([-2., 1.5, 21.])
    expected = origin + 2.5 * u - 0.5 * v
    expected_pixel = intrinsic @ expected
    h = intrinsic @ np.column_stack((u, v, origin))
    for homogeneous_scale in (1., -3.7, 0.014):
        pixel, face, center, ratio, orthogonality = projective_camera(h * homogeneous_scale, intrinsic, (2, -1), outward)
        if not (np.allclose(face, expected, rtol=0, atol=1e-10)
                and np.allclose(pixel, expected_pixel[:2] / expected_pixel[2], rtol=0, atol=1e-10)
                and np.allclose(center, expected - 0.5 * outward, rtol=0, atol=1e-10)
                and abs(ratio - 1) < 1e-10 and orthogonality < 1e-10):
            raise ValueError("Synthetic chart projection failed metric-scale or normal-sign check")


def metrics(errors):
    errors = np.asarray(errors)
    count = len(errors)
    within = int((np.abs(errors) <= 0.5).sum())
    return dict(count=count, within_half_block=within, within_half_block_fraction=within / count if count else None,
                median_error_blocks=float(np.median(np.abs(errors))) if count else None,
                median_signed_error_blocks=float(np.median(errors)) if count else None)


def depth_metrics(errors):
    return {method: metrics(errors[method]) for method in METHODS}


def source_fields(folder, saved, rgb_sha):
    fields = folder / "fields"
    path = fields / "receipt.json"
    check_hash(path, saved["depth_receipt_sha256"])
    receipt = read(path)
    if (receipt["source_sha256"], receipt["model_sha256"]["depth"], receipt["fields_sha256"]["depth"]) != (
            rgb_sha, V1_MODEL_SHA256, saved["depth_sha256"]):
        raise ValueError(f"Frozen source or depth model differs: {folder}")
    depth_file = fields / "depth.npz"
    check_hash(depth_file, saved["depth_sha256"])
    with np.load(depth_file, allow_pickle=False) as data:
        image = Image.fromarray(data["value"].astype(np.float32)).resize((1440, 900), Image.Resampling.BILINEAR)
    values = np.asarray(image, dtype=np.float64)
    if not np.isfinite(values).all():
        raise ValueError(f"Invalid archived depth field: {depth_file}")
    return values


def exported_cells(folder, source, intrinsic, export_support, parent):
    chart_path = folder / "charts.json"
    chart_packet = read(chart_path)
    if (chart_packet["source_sha256"], chart_packet["units"], chart_packet["normal_convention"]) != (
            source["rgb_sha256"], CHART_UNITS, "camera x right, y down, z forward"):
        raise ValueError(f"Chart source or projection convention differs: {folder}")
    paths = [chart_path, folder / "oriented-charts.json", folder / "assembly.json"]
    charts = read(paths[1])["charts"]
    assembly = read(paths[2])
    surfaces = {parent(chart["id"]): dict(exports={}, decisions=[]) for chart in charts}
    check_hash(folder / "reconstruction.zip", source["pack_sha256"])
    export_support(surfaces, charts, "v1", dict(assembly, folder=folder))
    by_id = {chart["id"]: chart for chart in charts}
    positions = {}
    chart_quality = {}
    for surface in surfaces.values():
        for cell in surface["exports"]["v1"]["cells"]:
            chart_id = cell["chart"]
            chart = by_id[chart_id]
            pixel, face, center, ratio, orthogonality = projective_camera(
                chart["H"], intrinsic, cell["uv"], chart["normal_camera"])
            point = tuple(a + b for a, b in zip(cell["xyz"], source["registration"], strict=True))
            positions[point] = (chart_id, pixel, float(face[2]), float(center[2]))
            chart_quality[chart_id] = dict(method=chart["method"], column_length_ratio=ratio,
                                           absolute_scaled_column_cosine=orthogonality,
                                           normal_camera=chart["normal_camera"])
    return positions, chart_quality, {path.name: digest(path) for path in paths}


def analyze(args):
    check_hash(args.development, DEVELOPMENT_SHA256)
    check_hash(args.checkpoint, CAMERA_SHA256)
    check_hash(args.calibration, CALIBRATION_SHA256)
    check_hash(args.ownership, OWNERSHIP_SHA256)
    check_hash(args.replay / "scores.json", SCORES_SHA256)
    actual = subprocess.check_output(["git", "-C", str(args.legacy), "rev-parse", "HEAD"], text=True).strip()
    if actual != V1_REVISION:
        raise ValueError("Use the pinned V1 replay checkout")
    sys.dont_write_bytecode = True
    training.__path__.append(str(args.legacy / "training"))
    sys.path.insert(0, str(args.legacy))
    from benchmark.mobile_surface_evidence import export_support, parent

    entries = {row["id"]: row for row in cohort(args.development)}
    replay = read(args.replay / "scores.json")
    if (replay["revision"], replay["development_sha256"], replay["train_sha256"]) != (
            V1_REVISION, DEVELOPMENT_SHA256, TRAIN_SHA256):
        raise ValueError("Frozen V1 replay is not from this pilot")
    historical = {row["id"]: row for row in read(args.ownership)["frames"]}
    calibrations = read(args.calibration)
    field_receipts = {row["id"]: row for row in calibrations["development_depth_diagnostics"]}
    fit = calibrations["fit"]
    slope, offset = fit["global_affine"]
    near, far = fit["clip_depth_blocks"]
    saved = torch.load(args.checkpoint, weights_only=True, map_location="cpu")
    if saved["snapshot"] != TRAIN_SHA256:
        raise ValueError("Use training-derived fixed intrinsics")
    intrinsic = np.asarray(saved["intrinsic"], dtype=np.float64)
    synthetic_check(intrinsic)

    all_exact_errors = defaultdict(list)
    all_photographed_errors = defaultdict(list)
    all_normal_sign = Counter()
    rows = []
    for source in replay["frames"]:
        name = source["id"]
        folder = args.replay / name / "build"
        positions, chart_quality, artifact_hashes = exported_cells(folder, source, intrinsic, export_support, parent)
        field = source_fields(folder, field_receipts[name], source["rgb_sha256"])
        # The candidate set, projective centers, and both depth values are source-only.
        candidates = {}
        for point, (chart_id, pixel, face, center) in positions.items():
            x, y = np.floor(pixel).astype(int)
            if 0 <= x < field.shape[1] and 0 <= y < field.shape[0]:
                global_depth = float(1 / np.clip(slope * field[y, x] + offset, 1 / far, 1 / near))
                candidates[point] = (chart_id, x, y, {"chart_face_depth": face, "chart_center_depth": center,
                                                     "calibrated_global_depth": global_depth})
        eligible_by_chart = Counter(chart_id for chart_id, *_ in candidates.values())
        rgb, owners, visible = frame(args.root, entries[name], "train")
        check_hash(rgb, source["rgb_sha256"])
        labels = read(rgb.parent / "labels.json")
        camera = labels["camera"]
        eye = np.asarray(camera["eye_world"])
        rotation = np.asarray(camera["world_to_camera_rotation"])
        reference_normals = {face["id"]: rotation @ face["normal_world"] for face in labels["faces"]}
        truth = {tuple(block["xyz_world"]) for block in visible.values()}
        if len(positions.keys() & truth) != source["correct"]:
            raise ValueError(f"V1 chart positions differ from frozen scores: {name}")
        exact_errors = defaultdict(list)
        photographed_errors = defaultdict(list)
        chart_exact = defaultdict(list)
        chart_photographed = defaultdict(list)
        normal_sign = Counter()
        for point, (chart_id, x, y, depths) in candidates.items():
            face_id = int(owners[y, x])
            owner = visible.get(face_id)
            if owner is None:
                continue
            actual_point = tuple(owner["xyz_world"])
            actual = (np.asarray(actual_point) + 0.5 - eye) @ rotation[2]
            chart_outward = np.asarray(chart_quality[chart_id]["normal_camera"])
            reference_outward = reference_normals[face_id]
            dot = chart_outward @ reference_outward / np.linalg.norm(chart_outward)
            normal_sign.update(photographed=1, same_hemisphere=int(dot > 0), same_face_at_cosine_0_9=int(dot >= 0.9),
                               same_forward_component_sign=int(chart_outward[2] * reference_outward[2] > 0))
            for method, predicted in depths.items():
                photographed_errors[method].append(predicted - actual)
                if actual_point == point:
                    exact_errors[method].append(predicted - actual)
            chart_photographed[chart_id].append(depths["chart_center_depth"] - actual)
            if actual_point == point:
                chart_exact[chart_id].append(depths["chart_center_depth"] - actual)
        all_normal_sign.update(normal_sign)
        for method in METHODS:
            all_exact_errors[method].extend(exact_errors[method])
            all_photographed_errors[method].extend(photographed_errors[method])
        for chart_id, quality in chart_quality.items():
            quality.update(eligible_source_anchors=eligible_by_chart[chart_id],
                           exact_chart_center_depth=metrics(chart_exact[chart_id]),
                           photographed_chart_center_depth=metrics(chart_photographed[chart_id]))
        rows.append(dict(id=name, family=source["family"], visible_owners=len(truth), exported=len(positions),
                         exact_positions=source["correct"], eligible_source_anchors=len(candidates),
                         photographed_centers=len(photographed_errors["chart_center_depth"]),
                         own_center=len(exact_errors["chart_center_depth"]), normal_sign=dict(normal_sign),
                         previous_rounded_quad_own_center=historical[name]["own_center"], charts=chart_quality,
                         chart_artifact_sha256=artifact_hashes, depth=depth_metrics(exact_errors),
                         photographed_depth=depth_metrics(photographed_errors)))
    if len(rows) != len(entries) or len(rows) != 16:
        raise ValueError("Expected every frozen primary development example")
    totals = {key: sum(row[key] for row in rows) for key in (
        "visible_owners", "exported", "exact_positions", "eligible_source_anchors", "photographed_centers",
        "own_center", "previous_rounded_quad_own_center")}
    chart_medians = [chart["photographed_chart_center_depth"]["median_error_blocks"]
                     for row in rows for chart in row["charts"].values()
                     if chart["photographed_chart_center_depth"]["count"]]
    chart_spread = dict(charts_with_photographed_centers=len(chart_medians),
                        min_median_error_blocks=min(chart_medians), median_of_median_errors_blocks=float(np.median(chart_medians)),
                        max_median_error_blocks=max(chart_medians))
    return dict(
        frozen_inputs=dict(v1_revision=V1_REVISION, v1_scores_sha256=SCORES_SHA256, ownership_sha256=OWNERSHIP_SHA256,
                           development_sha256=DEVELOPMENT_SHA256, checkpoint_sha256=CAMERA_SHA256,
                           calibration_sha256=CALIBRATION_SHA256, script_sha256=digest(Path(__file__)),
                           legacy_export_support_sha256=digest(Path(export_support.__code__.co_filename))),
        scope="No fit. Exact chart-projected centers of frozen RGB-only V1 exports. Report both registered exact "
              "owners and every photographed first-hit owner at an in-bounds source center pixel.",
        projection="Normalize K^-1 H by the mean of its first two column lengths; use the positive-depth sign. "
                   "Move half a block inward from the face along the signed V1 export normal.",
        comparison="Sample the archived V1 inverse-depth raster at the same native center pixel and apply the "
                   "previously frozen global training affine and clipping.",
        synthetic_projection_passed=True, intrinsic=intrinsic.tolist(), totals=totals,
        own_center_fraction_visible=totals["own_center"] / totals["visible_owners"],
        depth=depth_metrics(all_exact_errors), photographed_depth=depth_metrics(all_photographed_errors),
        source_outward_normal_facing_all_exports=True, reference_normal_sign=dict(all_normal_sign),
        chart_median_error_spread=chart_spread, frames=rows,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "development", "legacy", "replay", "checkpoint", "calibration", "ownership", "out"):
        parser.add_argument(f"--{name}", type=lambda path: Path(path).resolve(), required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Use a fresh output path")
    receipt = analyze(args)
    with args.out.open("x", encoding="utf-8") as output:
        json.dump(receipt, output, indent=2, allow_nan=False)
        output.write("\n")
    print(json.dumps({name: receipt[name] for name in (
        "totals", "depth", "photographed_depth", "reference_normal_sign", "chart_median_error_spread")}, indent=2))


if __name__ == "__main__":
    main()
