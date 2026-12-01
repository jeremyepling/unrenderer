"""Draw compact paired native-RGB examples from completed oracle trial receipts."""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from proposals import UNIT, homography, project
from run import read, write


CASES = {
    "undersized": "recessed-loggia-03-v1-p0-near-frontal-noon",
    "good": "courtyard-u-03-v1-p0-near-frontal-noon",
    "depth": "split-doorway-03-v1-p0-near-frontal-noon",
}
COLORS = {"qualified": (75, 255, 148), "background": (255, 178, 79),
          "parallel_other_depth": (236, 100, 226), "other": (214, 225, 241),
          "anchor": (99, 189, 255)}
TILE_WIDTH = 432
TILE_HEIGHT = 308
GAP = 12


def color(row):
    if row.get("unique_qualified"):
        return COLORS["qualified"]
    return COLORS.get(row["center_class"], COLORS["other"])


def case_tiles(rgb, row, input_quad, archived_quad):
    saved = [item for item in row["arms"]["archived_chart_observed"] if item.get("kept")]
    exact = [item for item in row["arms"]["exact_unit_quad"] if item.get("kept")]
    coordinates = np.concatenate([input_quad, archived_quad, *[item["quad"] for item in saved + exact]])
    lower = np.maximum(0, np.floor(coordinates.min(axis=0) - 25)).astype(int)
    upper = np.minimum(rgb.size, np.ceil(coordinates.max(axis=0) + 25)).astype(int)
    x0, y0, x1, y1 = [*lower, *upper]
    source = rgb.crop((x0, y0, x1, y1))
    scale = min(TILE_WIDTH / source.width, TILE_HEIGHT / source.height)
    image_width, image_height = round(source.width * scale), round(source.height * scale)
    displayed = source.resize((image_width, image_height), Image.Resampling.LANCZOS)
    left, top = (TILE_WIDTH - image_width) // 2, (TILE_HEIGHT - image_height) // 2
    actual_scale = np.array([image_width / source.width, image_height / source.height])
    outcomes = []
    for crop, proposals in ((None, []), (archived_quad, saved), (input_quad, exact)):
        tile = Image.new("RGB", (TILE_WIDTH, TILE_HEIGHT), "#111722")
        tile.paste(displayed, (left, top))
        draw = ImageDraw.Draw(tile)

        def outline(quad, stroke, line_width=2):
            screen = (np.asarray(quad) - lower) * actual_scale + [left, top]
            points = [tuple(point) for point in screen]
            draw.line([*points, points[0]], fill=(10, 14, 24), width=line_width + 2, joint="curve")
            draw.line([*points, points[0]], fill=stroke, width=line_width, joint="curve")

        for item in sorted(proposals, key=lambda proposal: bool(proposal.get("unique_qualified"))):
            outline(item["quad"], color(item))
        if crop is not None:
            outline(crop, COLORS["anchor"], line_width=4)
            center = project(homography(UNIT, np.asarray(crop)), [.5, .5])
            ax, ay = (center - lower) * actual_scale + [left, top]
            draw.ellipse((ax - 3, ay - 3, ax + 3, ay + 3), fill=COLORS["anchor"])
        outcomes.append(tile)
    return outcomes, dict(archived_qualified=sum(item.get("unique_qualified", False) for item in saved),
                          archived_proposals=len(saved), exact_qualified=sum(item.get("unique_qualified", False)
                                                                           for item in exact),
                          exact_proposals=len(exact), targets=len(row["targets"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("dataset", "oracle", "charts", "out"):
        parser.add_argument("--" + name, required=True, type=Path)
    args = parser.parse_args()
    rows = {row["id"]: row for row in read(args.oracle / "grades.json")}
    args.out.mkdir(parents=True, exist_ok=True)
    samples = {}
    for case, frame in CASES.items():
        original = args.dataset / "frames" / frame / "rgb.png"
        proposals = read(args.oracle / "proposals" / f"{frame}.json")
        source_cell = rows[frame]["archived_cell"]
        saved = read(args.charts / frame / "charts.json")["charts"]
        matrix = next(np.asarray(chart["H"]) for chart in saved if chart["id"] == source_cell["chart"])
        archived_quad = project(matrix, UNIT + source_cell["uv"])
        with Image.open(original) as image:
            result, figures = case_tiles(image.convert("RGB"), rows[frame], proposals["oracle_input_quad"],
                                         archived_quad)
        combined = Image.new("RGB", (3 * TILE_WIDTH + 2 * GAP, TILE_HEIGHT + 30), "#111722")
        draw = ImageDraw.Draw(combined)
        font = ImageFont.load_default(size=14)
        for index, (title, tile) in enumerate(zip(("Native screenshot", "Observed source chart",
                                                    "Supplied exact quad"), result, strict=True)):
            left = index * (TILE_WIDTH + GAP)
            draw.text((left + 10, 9), title, fill="#f2f5fa", font=font)
            combined.paste(tile, (left, 30))
        filename = f"{case}.webp"
        combined.save(args.out / filename, 'WEBP', quality=86, method=6)
        samples[case] = dict(frame=frame, image=filename) | figures
    write(args.out / "examples.json", samples)


if __name__ == "__main__":
    main()
