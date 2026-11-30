"""Audit fixed native source chart pitches and ruler witnesses against first-hit faces."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch

from evaluation.calibrated_depth_pilot import CAMERA_SHA256
from evaluation.calibrated_depth_support import read_frozen_calibration
from evaluation.front100_ruler_chart_validation import (
    FULL_BLOCK_LABEL_SCHEMA, HARMONIC_FACTORS, MAX_ALIAS_RELATIVE_ERROR, MIN_ALIAS_OWNERS,
    MIN_DOMINANT_PLANE_FRACTION, NORMAL_COSINE, classify, observe, project_chart, reference_geometry,
)
from evaluation.front100_ruler_multiplier import ARMS
from evaluation.native_scale_panel import NONSEALED, check
from evaluation.native_scale_score import SNAPSHOT_SHA256
from evaluation.texture_metric_scale import chart_convention, chart_intercept, read
from training.dataset import digest, frame


RAW_SCORES_SHA256 = "4d24ee066a39e976f4510fab34df6c109000f06c89371b94221668c1190e3bbd"
NATIVE_LABEL_SCHEMA = "visible-decorative-block-labels/v1"


def prepare(entry, root, cache, cached, saved, intrinsic, slope):
    name = entry["id"]
    if entry["split"] not in NONSEALED or Path(name).name != name or name in (".", ".."):
        raise ValueError("Only frozen nonsealed frame IDs are eligible")
    rgb = root / "frames" / name / "rgb.png"
    check(rgb, entry["files"]["rgb.png"])
    if (cached["rgb_sha256"], cached["charts_sha256"], cached["field_sha256"]) != (
            entry["files"]["rgb.png"], saved["chart_sha256"], saved["field_sha256"]):
        raise ValueError(f"Audit inputs differ from the saved source scores: {name}")
    charts = cache / name / "charts.json"
    fields = cache / f"{name}.npz"
    check(charts, cached["charts_sha256"])
    check(fields, cached["field_sha256"])
    packet = read(charts)
    chart_convention(packet, cached["rgb_sha256"])
    with np.load(fields, allow_pickle=False) as arrays:
        raw = arrays["depth"]
    projected = [(chart_intercept(chart, raw, intrinsic, slope)[0], project_chart(chart, intrinsic))
                 for chart in packet["charts"]]
    if [source for source, _ in projected] != saved["ruler"]["charts"]:
        raise ValueError(f"The original chart-level source gate did not replay: {name}")
    return rgb, projected


def witnessed_ids(anchors, owners, visible):
    result = set()
    for anchor in anchors:
        x, y = np.floor(anchor["pixel_xy"]).astype(np.int64)
        if 0 <= y < owners.shape[0] and 0 <= x < owners.shape[1]:
            block = visible.get(int(owners[y, x]))
            if block is not None:
                result.add(block["id"])
    return result


def good_metric(summary):
    return (summary["harmonic_signature"] == 1 and
            summary["dominant_plane"]["median_absolute_center_error_blocks"] <= .5)


def score_case(root, entry, cached, rgb, projected, saved, intrinsic):
    name = entry["id"]
    _, owners, visible = frame(root, entry, entry["split"])
    labels = read(rgb.with_name("labels.json"))
    if (labels["schema"] != NATIVE_LABEL_SCHEMA or set(labels["block_kinds"]) != {"full_cube"}
            or any(block["geometry_kind"] != "full_cube" for block in visible.values())
            or not np.allclose(labels["camera"]["K"], intrinsic, atol=.005, rtol=0)):
        raise ValueError(f"Native chart validation requires compatible full-cube references: {name}")
    labels = dict(labels, schema=FULL_BLOCK_LABEL_SCHEMA)
    geometry = reference_geometry(labels["camera"], labels)
    ruler = saved["ruler"]
    witnesses = witnessed_ids(ruler["anchors"] if ruler["applied"] else [], owners, visible)
    output = []
    for source, projection in projected:
        counts, observed = observe(projection, owners, visible, geometry) if projection is not None else (Counter(), [])
        trusted = [row for row in observed if row[4]]
        excluded = {row[0] for row in trusted} | witnesses
        held = [row for row in observed if not row[4] and row[0] not in excluded]
        metric = classify(trusted)
        withheld = classify(held)
        used = ruler["applied"] and source["id"] in ruler["eligible_chart_ids"]
        output.append(dict(id=source["id"], method=source["method"], source_reason=source["reason"],
                           source_used=used, counts=dict(counts), source_textured=metric,
                           other_owner_untrusted_cells=withheld, good_source_textured=good_metric(metric),
                           good_other_owners=good_metric(withheld)))
    placements = {mode: {arm: {key: values[arm][key] for key in ("own", "own_id", "extras")}
                         for arm in ARMS} for mode, values in saved["scores"].items()}
    return dict(id=name, family=entry["family"], distance_slice=entry["distance_slice"],
                chart_sha256=cached["charts_sha256"], applied=ruler["applied"], reason=ruler["reason"],
                gate_witness_owners=len(witnesses), placements=placements, charts=output)


def summarize(frames):
    counts = Counter()
    for frame_row in frames:
        counts["frames"] += 1
        counts["frames_with_good_chart"] += any(row["good_source_textured"] for row in frame_row["charts"])
        counts["frames_with_used_good_chart"] += any(row["source_used"] and row["good_source_textured"]
                                                       for row in frame_row["charts"])
        for chart in frame_row["charts"]:
            counts.update(charts=1, good=chart["good_source_textured"], used=chart["source_used"],
                          signed_compatible_centers=chart["counts"].get("same_signed_cube_face", 0),
                          normal_mismatch_centers=chart["counts"].get("normal_mismatch", 0),
                          photographed_centers=chart["counts"].get("photographed", 0),
                          source_eligible=(chart["source_reason"] == "eligible"),
                          other_owner_evaluable=bool(chart["other_owner_untrusted_cells"]["dominant_plane"]["owners"]),
                          other_owner_good=chart["good_other_owners"])
            metric = chart["source_textured"]
            counts["textured_evaluable"] += bool(metric["dominant_plane"]["owners"])
            if (ratio := metric["harmonic_signature"]) is not None:
                counts[f"ratio_{ratio:g}"] += 1
    return dict(counts)


def make_overlay(prepared, results, saved, path):
    grouped = defaultdict(list)
    for row in results:
        if any(projection is not None and projection[1] for _, projection in prepared[row["id"]][1]):
            grouped[row["family"]].append(row)
    pair = next((tuple(next(row for row in rows if row["applied"] == outcome) for outcome in (True, False))
                 for _, rows in sorted(grouped.items()) if {row["applied"] for row in rows} == {True, False}), None)
    if pair is None:
        return None
    width, height = 720, 450
    output = Image.new("RGB", (2 * width, height + 90), "#172031")
    draw = ImageDraw.Draw(output)
    try:
        heading = ImageFont.truetype("arial.ttf", 20)
        legend = ImageFont.truetype("arial.ttf", 17)
    except OSError:
        heading = legend = ImageFont.load_default()
    for index, row in enumerate(pair):
        name = row["id"]
        rgb, projected = prepared[name]
        x_offset = index * width
        with Image.open(rgb) as image:
            full_size = image.size
            output.paste(image.convert("RGB").resize((width, height), Image.Resampling.LANCZOS), (x_offset, 38))
        draw.text((x_offset + 12, 7), f"{'Accepted' if row['applied'] else 'Abstained'}  {name}",
                  font=heading, fill="#ffffff")
        for _, projection in projected:
            if projection is None:
                continue
            for pixel, _face, _center, _trusted in projection[1]:
                x, y = pixel
                if 0 <= x < full_size[0] and 0 <= y < full_size[1]:
                    px, py = x_offset + width * x / full_size[0], 38 + height * y / full_size[1]
                    draw.ellipse((px - 1.3, py - 1.3, px + 1.3, py + 1.3), fill="#ffc765")
        if row["applied"]:
            for anchor in saved[name]["ruler"]["anchors"]:
                x, y = anchor["pixel_xy"]
                px, py = x_offset + width * x / full_size[0], 38 + height * y / full_size[1]
                draw.ellipse((px - 2.4, py - 2.4, px + 2.4, py + 2.4), fill="#59f5ed", outline="#162435")
    draw.text((12, height + 57), "Amber  Projected chart cell centers       Cyan  Witnesses used by the accepted ruler",
              font=legend, fill="#ffffff")
    output.save(path, optimize=True)
    return [row["id"] for row in pair]


def run(args):
    start = perf_counter()
    torch.set_num_threads(1)
    check(args.snapshot, SNAPSHOT_SHA256)
    check(args.scores, RAW_SCORES_SHA256)
    scores = read(args.scores)
    receipt = args.cache / "receipt.json"
    check(receipt, scores["artifacts_sha256"]["cache"])
    check(args.camera_run / "camera.pt", CAMERA_SHA256)
    settings = torch.load(args.camera_run / "camera.pt", weights_only=True, map_location="cpu")
    intrinsic = np.asarray(settings["intrinsic"], dtype=np.float64)
    fit, _, _ = read_frozen_calibration(args.camera_run / "calibrated-depth.json")
    slope = fit["global_affine"][0]
    entries = read(args.snapshot)["frames"]
    cached = {row["id"]: row for row in read(receipt)["frames"]}
    saved = {row["id"]: row for row in scores["frames"]}
    if {row["id"] for row in entries} != cached.keys() or cached.keys() != saved.keys():
        raise ValueError("Native chart sources and completed score receipt must cover the same views")
    prepared = {row["id"]: prepare(row, args.root, args.cache, cached[row["id"]], saved[row["id"]],
                                  intrinsic, slope) for row in entries}
    results = [score_case(args.root, row, cached[row["id"]], *prepared[row["id"]], saved[row["id"]],
                          intrinsic) for row in entries]
    groups = {
        "all": summarize(results),
        "accepted": summarize([row for row in results if row["applied"]]),
        "abstained": summarize([row for row in results if not row["applied"]]),
        "near": summarize([row for row in results if row["distance_slice"] == "near"]),
        "relative_far": summarize([row for row in results if row["distance_slice"] == "relative_far"]),
    }
    chart_groups = {}
    for name, predicate in (
            ("source_used", lambda chart: chart["source_used"]),
            ("eligible_not_used", lambda chart: chart["source_reason"] == "eligible" and not chart["source_used"]),
            ("source_ineligible", lambda chart: chart["source_reason"] != "eligible")):
        chart_groups[name] = summarize([dict(row, charts=[chart for chart in row["charts"] if predicate(chart)])
                                        for row in results])
    if groups["all"]["charts"] != 144:
        raise ValueError("Expected all 144 emitted native charts")
    overlay_frames = make_overlay(prepared, results, saved, args.overlay) if args.overlay else None
    record = dict(snapshot_sha256=SNAPSHOT_SHA256, scores_sha256=RAW_SCORES_SHA256, chart_cache_sha256=digest(receipt),
                  code_sha256=digest(Path(__file__)),
                  config=dict(normal_cosine=NORMAL_COSINE, min_alias_owners=MIN_ALIAS_OWNERS,
                              min_dominant_plane_fraction=MIN_DOMINANT_PLANE_FRACTION,
                              harmonic_relative_error=MAX_ALIAS_RELATIVE_ERROR, harmonic_factors=HARMONIC_FACTORS),
                  overlay_frames=overlay_frames, overlay_sha256=digest(args.overlay) if overlay_frames else None,
                  groups=groups, chart_groups=chart_groups, frames=results, elapsed_seconds=perf_counter() - start)
    with args.out.open("x", encoding="utf-8") as handle:
        json.dump(record, handle, indent=2, allow_nan=False)
        handle.write("\n")
    print(json.dumps(dict(groups=groups, chart_groups=chart_groups, overlay_frames=overlay_frames), indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "snapshot", "scores", "cache", "camera-run", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--overlay", type=Path)
    args = parser.parse_args()
    if args.out.exists() or args.overlay is not None and args.overlay.exists():
        parser.error("Use fresh audit output paths")
    run(args)


if __name__ == "__main__":
    main()
