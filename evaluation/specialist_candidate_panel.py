"""Render the first frozen frame from each specialist-candidate audit fold."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

from evaluation.specialist_candidate_audit import AFFINE, ARMS
from training.dataset import digest, frame


REFERENCE_COLUMNS = (
    ("Exact own XYZ offered", (52, 182, 244)),
    ("Exact own XYZ + ID offered", (250, 183, 77)),
    ("Own XYZ + ID retained", (86, 218, 140)),
)


def fonts():
    regular = "C:/Windows/Fonts/arial.ttf"
    bold = "C:/Windows/Fonts/arialbd.ttf"
    try:
        return (ImageFont.truetype(bold, 23), ImageFont.truetype(bold, 18), ImageFont.truetype(regular, 15))
    except OSError:
        return tuple(ImageFont.load_default(size=size) for size in (23, 18, 15))


def masks(rows):
    by_owner = {row["owner_id"]: row["modes"]["common_affine"] for row in rows}
    return (
        {owner for owner, record in by_owner.items() if any(record[arm]["owned_xyz"] for arm in ARMS)},
        {owner for owner, record in by_owner.items() if any(record[arm]["joint_top3"] for arm in ARMS)},
        {owner for owner, record in by_owner.items() if record[AFFINE]["final_owned_patch_top1"]},
    )


def overlay(image, raster, visible, selected, color):
    by_face = np.zeros(int(raster.max()) + 1, dtype=np.uint8)
    for face, block in visible.items():
        by_face[face] = int(block["id"] in selected) * 210
    mask = Image.fromarray(by_face[raster]).resize(image.size, Image.Resampling.BOX)
    dim = ImageOps.grayscale(image).point(lambda gray: 45 + gray * .48).convert("RGB")
    return Image.composite(Image.new("RGB", image.size, color), dim, mask)


def render(args):
    summary = json.loads((args.audit / "summary.json").read_text(encoding="utf-8"))
    data = args.audit / "owners.jsonl"
    if digest(data) != summary["owner_jsonl_sha256"]:
        raise ValueError("Owner artifact changed")
    cohorts = summary["cohorts"]
    first_frames = {role: cohorts[role]["frames"][0] for role in ("primary", "secondary")}
    by_frame = {row["id"]: [] for row in first_frames.values()}
    with data.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            if row["frame_id"] in by_frame:
                by_frame[row["frame_id"]].append(row)

    title, heading, body = fonts()
    image_w, image_h = 354, 221
    margin, gap = 24, 12
    width = margin * 2 + image_w * 4 + gap * 3
    canvas = Image.new("RGB", (width, 708), (20, 27, 34))
    painter = ImageDraw.Draw(canvas)
    primary, muted = (244, 248, 250), (178, 194, 208)
    painter.text((margin, 17), "Which photographed owners make it from source proposals to the build?",
                 fill=primary, font=title)
    painter.text((margin, 48), "Both views use the affine build’s one score-time translation. "
                 "Color marks owners identified by reference labels during scoring.", fill=muted, font=body)
    for i, (role, selected) in enumerate(first_frames.items()):
        y = 83 + i * 288
        identifier = selected["id"]
        rgb, raster, visible = frame(args.root, selected, summary["producer_splits"][role])
        rows = by_frame[identifier]
        if len(rows) != len({block["id"] for block in visible.values()}):
            raise ValueError("Owner artifact does not cover the visual fixture")
        with Image.open(rgb) as source:
            image = source.convert("RGB").resize((image_w, image_h), Image.Resampling.LANCZOS)
        selected_owners = masks(rows)
        painter.text((margin, y), f"{role.capitalize()} · {identifier}", fill=primary, font=heading)
        painter.text((margin, y + 29), f"Observed RGB · {len(rows)} photographed owners", fill=primary, font=body)
        canvas.paste(image, (margin, y + 54))
        for column, ((label, color), owners) in enumerate(zip(REFERENCE_COLUMNS, selected_owners, strict=True), 1):
            x = margin + column * (image_w + gap)
            painter.text((x, y + 29), f"{label} · {len(owners)}", fill=color, font=body)
            canvas.paste(overlay(image, raster, visible, owners, color), (x, y + 54))

    legend_y = 665
    for x, color, label in (
        (margin, REFERENCE_COLUMNS[0][1], "Any geometry arm, before collision"),
        (margin + 410, REFERENCE_COLUMNS[1][1], "Same patch, any geometry arm, top 3 IDs"),
        (margin + 890, REFERENCE_COLUMNS[2][1], "Actual affine winner and top-1 ID"),
    ):
        painter.rounded_rectangle((x, legend_y, x + 14, legend_y + 14), radius=3, fill=color)
        painter.text((x + 22, legend_y - 2), label, fill=muted, font=body)
    with args.out.open("xb") as output:
        canvas.save(output, format="PNG", optimize=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "audit", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    render(parser.parse_args())


if __name__ == "__main__":
    main()
