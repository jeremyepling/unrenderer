"""Render a family-balanced builder portfolio from saved specialist audit data."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from evaluation.specialist_candidate_audit import AFFINE, ARMS, write_json
from evaluation.specialist_candidate_panel import REFERENCE_COLUMNS, fonts, masks, overlay
from training.dataset import digest, frame


COMMON = "common_affine"
CELL_WIDTH, CELL_HEIGHT = 600, 375
LABEL_COLORS = ((244, 248, 250), *(color for _, color in REFERENCE_COLUMNS))
EXTRA_COLOR = (246, 102, 166)
MARK_COLOR = (250, 241, 165)
FIXED = (
    ("screen-wall-07-v0-p0-near-frontal-afternoon", "fixed_geometry"),
    ("split-doorway-07-v0-p0-near-frontal-afternoon", "fixed_material"),
)
SCHEDULE = (
    ("verifier_gain", None), ("verifier_regression", None),
    ("geometry_gap", "near-frontal"), ("geometry_gap", "left"),
    ("geometry_strength", "near-frontal"), ("geometry_strength", "left"),
    ("retention_strength", "left"), ("retention_strength", "near-frontal"),
    ("shortlist_gap", "near-frontal"), ("shortlist_gap", "left"),
    ("shortlist_strength", "near-frontal"), ("shortlist_strength", "left"),
    ("retention_gap", "near-frontal"), ("retention_gap", "left"),
)
SELECTION = {
    "fixed_geometry": "Fixed screen-wall comparison",
    "fixed_material": "Fixed split-doorway comparison",
    "verifier_gain": "Largest gain in exact owner and ID from common-shift verifier swaps",
    "verifier_regression": "Largest loss in exact owner and ID from common-shift verifier swaps",
    "geometry_gap": "Lowest exact own XYZ coverage among remaining families and this angle",
    "geometry_strength": "Highest exact own XYZ coverage among remaining families and this angle",
    "shortlist_gap": "Lowest joint top-three yield among exact-XYZ owners in remaining families and this angle",
    "shortlist_strength": "Highest joint top-three yield among exact-XYZ owners in remaining families and this angle",
    "retention_gap": "Most joint top-three owners missing from the decoded affine result among remaining families and this angle",
    "retention_strength": "Highest decoded own top-1 retention among joint top-three owners in remaining families and this angle",
}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def board_inputs(audit, verifier):
    receipt = read(audit / "summary.json")
    verifier_receipt = read(verifier)
    if verifier_receipt["artifact_sha256"]["audit"] != digest(audit / "summary.json"):
        raise ValueError("Saved verifier used a different owner-audit run")
    owners = defaultdict(list)
    path = audit / "owners.jsonl"
    if digest(path) != receipt["owner_jsonl_sha256"]:
        raise ValueError("Owner JSONL differs from saved audit")
    with path.open(encoding="utf-8") as source:
        for line in source:
            row = json.loads(line)
            owners[row["frame_id"]].append(row)
    frames = {}
    for role, cohort in receipt["cohorts"].items():
        prior_verifier = {row["id"]: row for row in verifier_receipt["folds"][role]["frames"]}
        for entry in cohort["frames"]:
            identifier = entry["id"]
            source_rows = owners[identifier]
            truth, shortlist, final = masks(source_rows)
            saved_affine = entry["placement"][COMMON][AFFINE]
            scored = prior_verifier[identifier][COMMON]
            change = scored["verifier_equal_count_swap"]["own_id"] - scored["affine"]["own_id"]
            if len(final) != saved_affine["own_id"] or scored["affine"]["own_id"] != len(final):
                raise ValueError(f"Saved affine owner results differ for {identifier}")
            frames[identifier] = dict(entry=entry, owners=source_rows, split=receipt["producer_splits"][role],
                cohort=role, angle="near-frontal" if "-near-frontal-" in identifier else "left",
                family=entry["family"], masks=(truth, shortlist, final), visible=len(source_rows),
                exact=len(truth), joint=len(shortlist), retained=len(final), extras=saved_affine["extras"],
                verifier_change=change)
    return frames


def priority(row, kind):
    xyz_fraction = row["exact"] / row["visible"]
    joint_fraction = row["joint"] / max(1, row["exact"])
    retained_fraction = row["retained"] / max(1, row["joint"])
    if kind.startswith("verifier"):
        sign = 1 if kind == "verifier_gain" else -1
        return (sign * row["verifier_change"], row["joint"])
    return {
        "geometry_gap": (-xyz_fraction, row["visible"]),
        "geometry_strength": (xyz_fraction, row["exact"]),
        "shortlist_gap": (-joint_fraction, row["exact"]),
        "shortlist_strength": (joint_fraction, row["joint"]),
        "retention_gap": (row["joint"] - row["retained"], row["joint"]),
        "retention_strength": (retained_fraction, row["retained"]),
    }[kind]


def choose(frames):
    chosen = [(frames[name], kind) for name, kind in FIXED]
    families = {record["family"] for record, _ in chosen}
    for kind, angle in SCHEDULE:
        eligible = [row for row in frames.values() if row["family"] not in families
                    and (angle is None or row["angle"] == angle)]
        if kind == "shortlist_gap" and any(row["exact"] >= 12 for row in eligible):
            eligible = [row for row in eligible if row["exact"] >= 12]
        if kind == "retention_strength" and any(row["joint"] >= 6 for row in eligible):
            eligible = [row for row in eligible if row["joint"] >= 6]
        row = max(eligible, key=lambda row: (*priority(row, kind), row["entry"]["id"]))
        families.add(row["family"])
        chosen.append((row, kind))
    if len(chosen) != len(families) or families != {row["family"] for row in frames.values()}:
        raise ValueError("Portfolio must cover every family exactly once")
    return chosen


def marked_owners(row, kind):
    geometry, joint, final = row["masks"]
    if kind in ("fixed_geometry", "geometry_gap"):
        eligible = {owner["owner_id"] for owner in row["owners"]
                    if owner["modes"][COMMON][AFFINE]["eligible_patches"]}
        return eligible - geometry, "Eligible source owner without exact bank XYZ"
    if kind == "geometry_strength":
        return geometry, "Owner with exact bank XYZ"
    if kind in ("fixed_material", "shortlist_gap"):
        return geometry - joint, "Exact bank XYZ without the right ID at top three on that patch"
    if kind == "shortlist_strength":
        return joint, "Owner with same-patch exact XYZ and a top-three ID"
    if kind in ("retention_strength", "verifier_gain"):
        return final, "Exact decoded affine owner and ID"
    return joint - final, "Joint bank offer missing from the exact named affine output"


def strongest_region(highlight, raster, visible):
    by_face = np.zeros(int(raster.max()) + 1, dtype=np.uint8)
    for face, block in visible.items():
        by_face[face] = block["id"] in highlight
    pixels = by_face[raster]
    height, width = pixels.shape
    box_width, box_height = min(width, 340), min(height, 260)
    totals = np.pad(pixels.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    windows = totals[box_height:, box_width:] - totals[:-box_height, box_width:] - totals[box_height:, :-box_width] + totals[:-box_height, :-box_width]
    peak = windows.max()
    if not peak:
        return None
    centers = np.argwhere(windows == peak)
    target = np.argwhere(pixels).mean(axis=0)
    offset_to_target = centers + np.asarray([box_height, box_width]) / 2 - target
    y, x = centers[np.square(offset_to_target).sum(axis=1).argmin()]
    return [int(x), int(y), int(x + box_width), int(y + box_height)]


def extras_evidence(audit, row, size):
    entry = row["entry"]
    path = audit / "candidates" / f"{entry['id']}.npz"
    if not entry["candidate_artifact_sha256"] or not path.exists():
        return None
    if digest(path) != entry["candidate_artifact_sha256"]:
        raise ValueError(f"Cached source winner evidence differs for {entry['id']}")
    truth = {tuple(record["xyz"]) for record in row["owners"]}
    shift = np.asarray(entry["placement"][COMMON][AFFINE]["registration"])
    with np.load(path, allow_pickle=False) as archive:
        winners = archive[f"{AFFINE}_winner"]
        positions = archive[f"{AFFINE}_xyz"][winners] + shift
    mask = np.zeros(winners.shape, dtype=np.uint8)
    mask[winners] = [240 if tuple(point) not in truth else 0 for point in positions]
    if np.count_nonzero(mask) != row["extras"]:
        raise ValueError(f"Saved extra count did not match its evidence patches for {entry['id']}")
    return Image.fromarray(mask).resize(size, Image.Resampling.NEAREST)


def mark_region(painter, label, region, offset, native_shape, size):
    if region is None:
        return
    x, y = offset
    sw, sh = (after / before for after, before in zip(size, native_shape, strict=True))
    x0, y0, x1, y1 = region
    left, top, right, bottom = round(x + x0 * sw), round(y + y0 * sh), round(x + x1 * sw), round(y + y1 * sh)
    for start in range(left, right, 14):
        painter.line((start, top, min(start + 7, right), top), fill=MARK_COLOR, width=3)
        painter.line((start, bottom, min(start + 7, right), bottom), fill=MARK_COLOR, width=3)
    for start in range(top, bottom, 14):
        painter.line((left, start, left, min(start + 7, bottom)), fill=MARK_COLOR, width=3)
        painter.line((right, start, right, min(start + 7, bottom)), fill=MARK_COLOR, width=3)
    painter.rounded_rectangle((left + 5, top + 5, left + 46, top + 27), radius=4, fill=(29, 28, 31))
    painter.text((left + 12, top + 8), label, fill=MARK_COLOR, font=fonts()[2])


def panel(path, case_id, row, clean, raster, visible, region, extras):
    title, heading, body = fonts()
    margin, gap = 20, 12
    size = CELL_WIDTH, CELL_HEIGHT
    width = CELL_WIDTH * 2 + 2 * margin + gap
    spacing = CELL_HEIGHT + 40
    height = 73 + spacing + 24 + CELL_HEIGHT + 68
    canvas = Image.new("RGB", (width, height), (20, 27, 34))
    painter = ImageDraw.Draw(canvas)
    primary, muted = (244, 248, 250), (178, 194, 208)
    painter.text((margin, 13), f"{case_id}  {row['entry']['id']}", fill=primary, font=title)
    painter.text((margin, 43), "Saved reference scoring · one common affine translation · dashed box marks a review region",
                 fill=muted, font=body)
    original = clean.resize(size, Image.Resampling.LANCZOS)
    pictures = [original, *(overlay(original, raster, visible, chosen, color)
                            for chosen, (_, color) in zip(row["masks"], REFERENCE_COLUMNS, strict=True))]
    evidence = extras is not None
    if evidence:
        last = pictures[-1]
        pictures[-1] = Image.composite(Image.new("RGB", size, EXTRA_COLOR), last, extras)
    captions = (
        f"Observed RGB  ·  {row['visible']} photographed owners",
        f"Any geometry arm, exact own XYZ offered  ·  {row['exact']}",
        f"Exact own XYZ and top-three ID offered on one patch  ·  {row['joint']}",
        f"Exact own XYZ and top-1 ID retained by affine  ·  {row['retained']}",
    )
    for column, (graph, caption, color) in enumerate(zip(pictures, captions, LABEL_COLORS, strict=True)):
        x = margin + (column % 2) * (CELL_WIDTH + gap)
        y = 73 + (column // 2) * spacing
        painter.text((x, y), caption, fill=color, font=heading)
        offset = x, y + 24
        canvas.paste(graph, offset)
        mark_region(painter, case_id, region, offset, clean.size, size)
    painter.text((margin, height - 28), "Aqua, gold and green show reference-scored ownership. "
                 "Local ruler, edge and candidate-world projection are unavailable in this receipt.", fill=muted, font=body)
    extra_label = f"Magenta dots show source patches of {row['extras']} extra affine winners." if evidence else (
        f"{row['extras']} extra affine winners. Source patch footprints are unavailable.")
    painter.text((margin + CELL_WIDTH + gap, height - 54), extra_label, fill=EXTRA_COLOR, font=body)
    with path.open("xb") as output:
        canvas.save(output, format="JPEG", quality=73, optimize=True, subsampling=2)


def render(args):
    detailed = board_inputs(args.audit, args.verifier)
    rows = choose(detailed)
    args.out.mkdir(parents=True, exist_ok=False)
    output = []
    for i, (row, kind) in enumerate(rows, 1):
        case_id = f"R{i:02d}"
        rgb, raster, visible = frame(args.root, row["entry"], row["split"])
        highlighted, meaning = marked_owners(row, kind)
        region = strongest_region(highlighted, raster, visible)
        extras = extras_evidence(args.audit, row, (CELL_WIDTH, CELL_HEIGHT))
        source_name, panel_name = f"{case_id}-source.jpg", f"{case_id}-panels.jpg"
        with Image.open(rgb) as screenshot:
            clean = screenshot.convert("RGB")
        with (args.out / source_name).open("xb") as destination:
            clean.save(destination, format="JPEG", quality=84, optimize=True, subsampling=2)
        panel(args.out / panel_name, case_id, row, clean, raster, visible, region, extras)
        output.append(dict(case_id=case_id, frame_id=row["entry"]["id"], cohort=row["cohort"], family=row["family"],
            angle=row["angle"], issue=kind, inclusion=SELECTION[kind], base_frame_receipt=row["entry"]["frame_sha256"],
            original_rgb_sha256=digest(rgb), clean_copy=source_name, overlays=panel_name, source_size=list(clean.size),
            panel_image_scale_xy=[CELL_WIDTH / clean.width, CELL_HEIGHT / clean.height],
            focus_xyxy_source_pixels=region, focus_label=meaning, projected_extra_voxels_available=False,
            extra_source_patches_available=extras is not None, **{key: row[key] for key in (
                "visible", "exact", "joint", "retained", "extras", "verifier_change")}))
        print(f"{case_id} {row['entry']['id']} {kind} {region}", flush=True)
    write_json(args.out / "manifest.json", dict(base_audit_sha256=digest(args.audit / "summary.json"),
            source_verifier_sha256=digest(args.verifier), review_count=len(output),
            selection="The two prior fixed comparison frames followed by sequential issue slots, eight families per fold. "
                      "Each family is used once. Ties favor higher diagnostic count, then lexical frame ID. "
                      "The optional candidate overlays use archived label-side evidence only.",
            coordinates="XYXY in original screenshot pixels. Origin at top left with exclusive last coordinates. "
                        "Clean JPEG dimensions match the retained source PNG; no overlay or crop is applied.",
            panel_notes="The colored dots for extras are saved winner source patch footprints. "
                        "The actual 3D voxel projections, explicit edges and texture rulers are not available.", frames=output))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("root", "audit", "verifier", "out"):
        parser.add_argument(f"--{option}", type=Path, required=True)
    render(parser.parse_args())


if __name__ == "__main__":
    main()
