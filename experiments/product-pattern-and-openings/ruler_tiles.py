"""Render source images and saved ruler builds at common scale."""

import argparse
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from ruler_experiment import ATLAS, MULTIPLIER, PRIOR, ROOT, read
from ruler_local import GLOBAL, LOCAL
from training.dataset import frame

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "product-camera-texture"))
from render_builds import CELL, colors, coordinates, draw_views


EXAMPLES = (
    "recessed-bays-01-v1-p0-near-frontal-noon",
    "parallel-sheds-00-v0-p0-near-frontal-noon",
)


def render(entry, folder, row):
    name = entry["id"]
    image, _, visible = frame(ROOT, entry, entry["split"])
    truth = {tuple(block["xyz_world"]): block["block_id"] for block in visible.values()}
    metrics = row["placement"]["ordinary"]
    methods = (MULTIPLIER, LOCAL, GLOBAL)
    models = [truth, *(coordinates(read(folder / "builds" / arm / f"{name}.json"), metrics[arm]["registration"])
                       for arm in methods)]
    rotation = np.asarray(read(image.with_name("labels.json"))["camera"]["world_to_camera_rotation"])
    direction = -rotation[2] * .58 + rotation[0] * .83 + np.array([0, .24, 0])
    palette = colors(ATLAS, {block for model in models for block in model.values()})
    reference, incumbent, local, global_ = draw_views(models, direction, palette)
    width, height = CELL
    gap = 12
    heading = 38
    positions = [(gap + col * (width + gap), heading + row * (height + 37)) for row in range(2) for col in range(3)]
    figure = Image.new("RGB", (3 * width + 4 * gap, 2 * (height + 37) + heading + 14), "#f5f7fb")
    draw = ImageDraw.Draw(figure)
    title = ImageFont.truetype("C:/Windows/Fonts/segoeuib.ttf", 21)
    label = ImageFont.truetype("C:/Windows/Fonts/segoeuib.ttf", 17)
    notes = ImageFont.truetype("C:/Windows/Fonts/segoeui.ttf", 16)
    draw.text((gap, 7), name, fill="#172031", font=title)
    with Image.open(image) as original:
        photo = original.convert("RGB")
        photo.thumbnail((width, height), Image.Resampling.LANCZOS)
    panel = Image.new("RGB", CELL, "#dbe5ef")
    panel.paste(photo, ((width - photo.width) // 2, (height - photo.height) // 2))
    headings = ("Source screenshot", "Visible reference", "Incumbent multiplier", "Correction on the chart", "Correction across the build")
    for picture, text, (x, y) in zip((panel, reference, incumbent, local, global_), headings, positions[:5], strict=True):
        draw.text((x + 2, y), text, fill="#172031", font=label)
        figure.paste(picture, (x, y + 24))
    x, y = positions[5]
    text = ["All plots share the same scale and viewing direction.",
            "The evaluator aligns each output as a whole.", "", "Photographed coordinate and ID  /  extras"]
    for arm, caption in zip(methods, ("Incumbent", "Chart only", "Across the build"), strict=True):
        row_metrics = metrics[arm]
        text.append(f"{caption}    {row_metrics['own_id']:,}  /  {row_metrics['extras']:,}")
    draw.multiline_text((x + 2, y + 30), "\n".join(text), fill="#172031", font=notes, spacing=9)
    return figure


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("run", type=Path)
    cli.add_argument("--panel", type=Path, default=PRIOR / "panel.json")
    cli.add_argument("--examples", nargs="+", default=EXAMPLES)
    args = cli.parse_args()
    entries = {entry["id"]: entry for entry in read(args.panel)["frames"]}
    rows = {row["id"]: row for row in read(args.run / "scores.json")["frames"]}
    folder = args.run / "tiles"
    folder.mkdir(exist_ok=True)
    for name in args.examples:
        out = folder / f"{name}.jpg"
        render(entries[name], args.run, rows[name]).save(out, quality=92, optimize=True)
        print(out)


if __name__ == "__main__":
    main()
