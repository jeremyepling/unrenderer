"""Estimate a source-only DA2 inverse-depth intercept from native textured block charts."""

import argparse
from collections import Counter
from hashlib import sha256
from inspect import getsource
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from time import perf_counter

import numpy as np

from evaluation.cache_front100_vision import DATASET, LEGACY_REVISION, MODELS, verify_rgb, verify_snapshot
from evaluation.pretrained_normal_audit import STRIDE
from training.dataset import digest


CHART_UNITS = "Integer lower-left cell corner (u,v), u right and v up. H maps corners to source pixels."
NORMAL_CONVENTION = "camera x right, y down, z forward"
ALLOWED_METHODS = frozenset(("connected-source-atlas", "independent-texture-fold", "local-texture-anchors",
                             "local-atlas-window", "empty-grid-native-atlas"))
RULER_DEPTH_RANGE = (4.0, 128.0)
SAMPLE_PIXEL_CENTER = 2.5
MIN_CELL_CONFIDENCE = 0.60
MIN_CELL_COVERAGE = 0.75
MIN_CELL_PIXELS = 8.0
MIN_FACE_COSINE = 0.40
MIN_NORMAL_AGREEMENT = 0.90
MAX_COLUMN_RATIO = 1.12
MAX_COLUMN_COSINE = 0.12
MIN_ANCHORS_PER_CHART = 8
MIN_SINGLE_CHART_ANCHORS = 12
MIN_AXIS_CELLS = 3
MAX_CHART_INTERCEPT_MAD = 0.007
MAX_BETWEEN_CHART_INTERCEPT_RANGE = 0.010
MAX_INTERCEPT_CHANGE = 0.025
MIN_INVERSE_DEPTH = 1e-6


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def chart_convention(packet, rgb_sha256=None):
    if (packet["units"], packet["normal_convention"]) != (CHART_UNITS, NORMAL_CONVENTION):
        raise ValueError("Unexpected native chart projection contract")
    if rgb_sha256 is not None and packet["source_sha256"] != rgb_sha256:
        raise ValueError("Chart packet source RGB hash differs")


def sample_inverse(field, pixels):
    """Bilinear interpolation between the 4-pixel sampled field's actual centers."""
    xy = (pixels - SAMPLE_PIXEL_CENTER) / STRIDE
    size = np.asarray(field.shape[::-1])
    valid = np.isfinite(xy).all(1) & ((xy >= 0) & (xy <= size - 1)).all(1)
    scaled = xy[valid]
    lower = np.floor(scaled).astype(np.int64)
    upper = np.minimum(lower + 1, size - 1)
    x0, y0 = lower.T
    x1, y1 = upper.T
    fx, fy = (scaled - lower).T
    values = np.full(len(pixels), np.nan)
    values[valid] = ((field[y0, x0] * (1 - fx) + field[y0, x1] * fx) * (1 - fy)
                     + (field[y1, x0] * (1 - fx) + field[y1, x1] * fx) * fy)
    return values


def textured_witnesses(chart):
    return [(cell["u"], cell["v"]) for cell in chart["cells"] if not cell.get("fallback")
            and cell.get("confidence", 0) >= MIN_CELL_CONFIDENCE
            and cell.get("observed_fraction", cell.get("mask_coverage", 0)) >= MIN_CELL_COVERAGE]


def chart_intercept(chart, raw_inverse, intrinsic, slope):
    diagnostic = dict(id=chart["id"], method=chart.get("method"), total_cells=len(chart["cells"]))
    if chart.get("method") not in ALLOWED_METHODS:
        return dict(**diagnostic, reason="chart has no accepted texture provenance"), []
    witnesses = textured_witnesses(chart)
    diagnostic["textured_witnesses"] = len(witnesses)
    if len(witnesses) < MIN_ANCHORS_PER_CHART:
        return dict(**diagnostic, reason="insufficient high-confidence photographed texture witnesses"), []

    h = np.asarray(chart["H"], dtype=np.float64)
    normal = np.asarray(chart["normal_camera"], dtype=np.float64)
    if h.shape != (3, 3) or normal.shape != (3,) or not (np.isfinite(h).all() and np.isfinite(normal).all()):
        return dict(**diagnostic, reason="invalid camera homography or face normal"), []
    matrix = np.linalg.solve(intrinsic, h)
    lengths = np.linalg.norm(matrix[:, :2], axis=0)
    normal_norm = np.linalg.norm(normal)
    if min(lengths) < 1e-10 or normal_norm < 1e-8:
        return dict(**diagnostic, reason="degenerate metric tangent or face normal"), []
    normal = normal / normal_norm
    normalized_axes = matrix[:, :2] / lengths
    ratio = float(max(lengths) / min(lengths))
    cosine = float(abs(normalized_axes[:, 0] @ normalized_axes[:, 1]))
    cross = np.cross(normalized_axes[:, 0], normalized_axes[:, 1])
    agreement = float(abs(cross @ normal) / max(np.linalg.norm(cross), 1e-10))
    diagnostic.update(column_length_ratio=ratio, absolute_column_cosine=cosine, face_normal_agreement=agreement)
    if ratio > MAX_COLUMN_RATIO or cosine > MAX_COLUMN_COSINE or agreement < MIN_NORMAL_AGREEMENT:
        return dict(**diagnostic, reason="metric tangents or normal disagree"), []

    uv = np.asarray(witnesses, dtype=np.float64)
    coordinates = np.column_stack((uv + 0.5, np.ones(len(uv))))
    homogeneous = coordinates @ h.T
    with np.errstate(divide="ignore", invalid="ignore"):
        pixels = homogeneous[:, :2] / homogeneous[:, 2:]
        spans = []
        for axis in range(2):
            shifted = homogeneous + h[:, axis]
            spans.append(np.linalg.norm(shifted[:, :2] / shifted[:, 2:] - pixels, axis=1))
    sign = np.sign(np.median(homogeneous[:, 2]))
    face = (coordinates @ matrix.T) * (sign / lengths.mean())
    facing = -(face @ normal) / np.maximum(np.linalg.norm(face, axis=1), 1e-10)
    center_depth = face[:, 2] - 0.5 * normal[2]
    inverse = sample_inverse(raw_inverse, pixels)
    accepted = (np.isfinite(inverse) & (face[:, 2] > 0) & (facing >= MIN_FACE_COSINE)
                & (np.minimum(*spans) >= MIN_CELL_PIXELS) & (center_depth >= RULER_DEPTH_RANGE[0])
                & (center_depth <= RULER_DEPTH_RANGE[1]))
    diagnostic["geometric_witnesses"] = int(accepted.sum())
    if accepted.sum() < MIN_ANCHORS_PER_CHART or any(len(np.unique(uv[accepted, axis])) < MIN_AXIS_CELLS for axis in range(2)):
        return dict(**diagnostic, reason="insufficient spanning chart support after perspective gating"), []
    inverse, pixels, center_depth, uv = inverse[accepted], pixels[accepted], center_depth[accepted], uv[accepted]
    residuals = 1 / center_depth - slope * inverse
    intercept = float(np.median(residuals))
    mad = float(np.median(np.abs(residuals - intercept)))
    diagnostic.update(intercept=intercept, intercept_mad=mad)
    if mad > MAX_CHART_INTERCEPT_MAD:
        return dict(**diagnostic, reason="texture ruler and DA2 disagree within this chart"), []
    anchors = [dict(chart_id=chart["id"], uv=coord.astype(int).tolist(), pixel_xy=pixel.tolist(),
                    chart_depth_blocks=float(depth), raw_inverse=float(raw), inverse_intercept=float(value))
               for coord, pixel, depth, raw, value in zip(uv, pixels, center_depth, inverse, residuals, strict=True)]
    return dict(**diagnostic, reason="eligible"), anchors


def estimate_metric_scale(chart_packet, raw_inverse, intrinsic, slope, baseline_intercept, *, valid=None):
    """Pick one pose-independent intercept with source evidence only, or preserve baseline exactly."""
    chart_convention(chart_packet)
    if raw_inverse.ndim != 2 or not np.isfinite(raw_inverse).all() or not (np.isfinite(slope) and slope > 0):
        raise ValueError("Expected a finite 2D inverse depth field and positive frozen slope")
    diagnostics, by_surface = [], {}
    for chart in chart_packet["charts"]:
        diagnostic, anchors = chart_intercept(chart, raw_inverse, intrinsic, slope)
        diagnostics.append(diagnostic)
        if anchors:
            parent = re.sub(r"(?:~p\d+|-wall-\d+)+$", "", chart["id"])
            current = by_surface.get(parent)
            rank = (-len(anchors), diagnostic["intercept_mad"], chart["id"])
            if current is None or rank < current[0]:
                by_surface[parent] = (rank, diagnostic, anchors)
    rulers = [row[1] for row in by_surface.values()]
    anchors = [anchor for row in by_surface.values() for anchor in row[2]]
    result = dict(applied=False, intercept=float(baseline_intercept), candidate_intercept=None,
                  anchor_count=len(anchors), anchors=anchors, eligible_chart_ids=[row["id"] for row in rulers],
                  charts=diagnostics, reason="insufficient independent texture ruler support")
    if len(rulers) < 2 and len(anchors) < MIN_SINGLE_CHART_ANCHORS:
        return result
    estimates = np.asarray([row["intercept"] for row in rulers])
    intercept = float(np.median(estimates))
    result["candidate_intercept"] = intercept
    if np.ptp(estimates) > MAX_BETWEEN_CHART_INTERCEPT_RANGE:
        return dict(result, reason="independent ruler charts disagree")
    if abs(intercept - baseline_intercept) > MAX_INTERCEPT_CHANGE:
        return dict(result, reason="ruler shift exceeds the predeclared inverse-depth bound")
    mask = np.ones_like(raw_inverse, dtype=bool) if valid is None else valid
    revised = slope * raw_inverse[mask] + intercept
    if not len(revised) or not (revised > MIN_INVERSE_DEPTH).all():
        return dict(result, reason="ruler intercept gives nonpositive foreground depth")
    return dict(result, applied=True, intercept=intercept, reason="source ruler accepted")


def write_receipt(path, receipt):
    pending = path.with_suffix(".json.tmp")
    pending.write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    pending.replace(path)


def produce(args):
    start = perf_counter()
    frames_root = args.fixture_root / "frames" / DATASET
    entries = verify_snapshot(read(args.snapshot), frames_root / "manifest.json", frames_root)
    if args.limit is not None and not 1 <= args.limit <= len(entries):
        raise ValueError("Invalid private smoke prefix length")
    sources = verify_rgb(frames_root, entries[:args.limit])
    revision = subprocess.check_output(["git", "-C", str(args.legacy), "rev-parse", "HEAD"], text=True).strip()
    if revision != LEGACY_REVISION:
        raise ValueError("Use the pinned archived source-only chart producer")
    sys.dont_write_bytecode = True
    for path in (args.runtime / "onnxruntime-1.23.2", args.runtime / "opencv-4.12.0.88", args.legacy):
        sys.path.insert(0, str(path))
    import training
    training.__path__.append(str(args.legacy / "training"))
    from engine import surface_fields
    from engine.floating import build

    os.environ["MCIR_PREPARED_ATLAS_26_3"] = str(args.atlas)
    for kind, expected in MODELS.items():
        env, filename, weight_sha = surface_fields.MODELS[kind]
        if (filename, weight_sha) != expected:
            raise ValueError(f"Unexpected archived source model: {kind}")
        os.environ[env] = str(args.runtime / "surface-models" / filename)
    surface_fields.SETTINGS["threads"] = args.threads
    metadata = dict(snapshot_sha256=digest(args.snapshot), legacy_revision=revision, frame_limit=args.limit,
                    atlas_sha256=digest(args.atlas / "atlas.json"), model_sha256={k: v[1] for k, v in MODELS.items()},
                    preprocessing=dict(surface_fields.SETTINGS), archived_builder_sha256=digest(Path(build.__code__.co_filename)),
                    producer_sha256=sha256(getsource(produce).encode()).hexdigest())
    receipt_path = args.out / "receipt.json"
    if args.out.exists():
        if not args.resume:
            raise ValueError("Use a fresh private chart directory or --resume")
        receipt = read(receipt_path)
        if any(receipt.get(key) != value for key, value in metadata.items()):
            raise ValueError("Archived geometry resume provenance differs")
    else:
        args.out.mkdir(parents=True, exist_ok=False)
        receipt = dict(**metadata, complete=False, frames=[])
        write_receipt(receipt_path, receipt)
    rows = receipt["frames"]
    if len(rows) > len(sources) or (receipt["complete"] and len(rows) != len(sources)):
        raise ValueError("Chart receipt has inconsistent frame coverage")
    for row, (_, name, rgb_sha) in zip(rows, sources):
        path = args.out / name / "charts.json"
        if (row["id"], row["rgb_sha256"], row["charts_sha256"]) != (name, rgb_sha, digest(path)):
            raise ValueError(f"Chart cache provenance differs: {name}")
        chart_convention(read(path), rgb_sha)
    if receipt["complete"]:
        print(f"Verified {len(rows)} complete chart packets", flush=True)
        return
    prev_seconds = receipt.get("elapsed_seconds", 0.0)
    for rgb, name, rgb_sha in sources[len(rows):]:
        frame_start = perf_counter()
        folder = args.out / name
        build(rgb, folder)
        path = folder / "charts.json"
        packet = read(path)
        chart_convention(packet, rgb_sha)
        rows.append(dict(id=name, rgb_sha256=rgb_sha, charts_sha256=digest(path), chart_count=len(packet["charts"]),
                         elapsed_seconds=perf_counter() - frame_start))
        receipt.update(elapsed_seconds=prev_seconds + perf_counter() - start)
        write_receipt(receipt_path, receipt)
        print(f"{len(rows)}/{len(sources)} {name}: {len(packet['charts'])} source charts, {rows[-1]['elapsed_seconds']:.1f}s", flush=True)
    receipt.update(complete=True, elapsed_seconds=prev_seconds + perf_counter() - start)
    write_receipt(receipt_path, receipt)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("fixture-root", "snapshot", "legacy", "runtime", "atlas", "out"):
        parser.add_argument("--" + name, type=lambda path: Path(path).resolve(), required=True)
    parser.add_argument("--threads", type=int, choices=(1, 2), default=2)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--resume", action="store_true")
    produce(parser.parse_args())


if __name__ == "__main__":
    main()
