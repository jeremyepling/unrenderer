"""Render selected matched crop gains, regressions, and unresolved material examples."""

import argparse
from collections import Counter
import gzip
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from material_track import OUT, check, read, write
from material_rank import GRID


BG = "#f5f3ee"
TEXT = "#1e2430"
SUBTLE = "#545b68"
STRONG = "#146f5f"
WEAK = "#a13d23"
OCR_MARK = "#ffe258"
MARGIN = 34


def font(size, bold=False):
    path = Path("C:/Windows/Fonts") / ("segoeuib.ttf" if bold else "segoeui.ttf")
    return ImageFont.truetype(path, size) if path.exists() else ImageFont.load_default(size=size)


def readable(name):
    return name.removeprefix("minecraft:").replace("_", " ")


def rank_hit(record, arm, truth):
    match = record["chart"]["full"]["matches"]["closed"][arm]
    return match["top"][:1] == [truth]


def choose_cases(run, source, scores):
    audit = []
    ranks = {}
    for frame in scores["frames"]:
        name = frame["id"]
        with gzip.open(run / "source" / f"{name}.json.gz", "rt", encoding="utf-8") as stream:
            ranks[name] = [json.loads(line) for line in stream]
        ownership = run / "crop-ownership" / f"{name}.json"
        check(ownership, frame["crop_ownership_sha256"])
        for own in read(ownership):
            if not own["winner_own"] or own["full"] < .8:
                continue
            index = own["index"]
            target = own["truth"]
            record = ranks[name][index]
            color = rank_hit(record, "chroma", target)
            rgb = rank_hit(record, "rgb_common", target)
            pattern = rank_hit(record, "pattern", target)
            combined = rank_hit(record, "pattern_then_chroma", target)
            if combined and not rgb:
                kind = "pattern+color gained"
            elif rgb and not combined:
                kind = "RGB recovered"
            elif color and not pattern:
                kind = "Chroma recovered the ID that pattern missed"
            elif pattern and not color:
                kind = "Pattern recovered the ID that chroma missed"
            elif not (rgb or color or pattern or combined):
                kind = "all atlas arms missed"
            else:
                continue
            audit.append(dict(id=name, index=index, frame=frame, record=record, kind=kind,
                              fraction=own["full"], truth=target))
    limits = {"pattern+color gained": 8, "RGB recovered": 3, "Chroma recovered the ID that pattern missed": 3,
              "Pattern recovered the ID that chroma missed": 3, "all atlas arms missed": 3}
    seen = set()
    picked = []
    for case in sorted(audit, key=lambda row: (not row["frame"]["fit_family_overlap"], row["fraction"],
                                                 row["record"]["chart"]["min_side"], row["id"], -row["index"]),
                       reverse=True):
        group = case["kind"]
        key = (group, case["frame"]["family"])
        if limits[group] > 0 and key not in seen:
            picked.append(case)
            seen.add(key)
            limits[group] -= 1
    return picked


def load_atlas_graphics(source):
    directory = Path(source["paths"]["atlas"])
    metadata = directory / "atlas.json"
    check(metadata, source["atlas"]["metadata_sha256"])
    info = read(metadata)
    image = directory / info["atlas"]
    check(image, source["atlas"]["png_sha256"])
    textures = {row["id"]: row for row in info["textures"]}
    by_index = [textures[asset] for asset in source["atlas_assets"]]
    with Image.open(image) as atlas:
        sprites = []
        for row in by_index:
            x, y, w, h = row["rect"]
            sprites.append(np.asarray(atlas.crop((x, y, x + w, y + h)).convert("RGBA")))
    return by_index, sprites


def mark(draw, quad, offset, scale):
    points = [tuple((p - offset) * scale) for p in quad]
    draw.line(points + points[:1], fill=OCR_MARK, width=4)


def inside_bounds(quad, image):
    low = np.maximum(0, np.floor(quad.min(0) - 18)).astype(int)
    high = np.minimum(image.size, np.ceil(quad.max(0) + 18)).astype(int)
    return (*low, *high)


def tile(image, position, pixels, size=(138, 138)):
    piece = Image.fromarray(pixels).resize(size, Image.Resampling.NEAREST)
    image.paste(piece, position, piece if piece.mode == "RGBA" else None)


def render(case, run, source, with_poses, sprites, target):
    name = case["id"]
    rgb = Path(source["paths"]["root"]) / "frames" / name / "rgb.png"
    with Image.open(rgb) as opened:
        photograph = opened.convert("RGB")
    with np.load(run / "source" / f"{name}.npz", allow_pickle=False) as maps:
        sample = maps["xy"][case["index"]]
        quad = maps["quad"][case["index"]]

    page = Image.new("RGB", (1280, 928), BG)
    draw = ImageDraw.Draw(page)
    title = case["kind"][0].upper() + case["kind"][1:]
    draw.text((MARGIN, 20), title, fill=TEXT, font=font(33, True))
    draw.text((MARGIN, 61), name, fill=SUBTLE, font=font(23))
    record = case["record"]
    world = tuple(a + b for a, b in zip(record["xyz"], case["frame"]["registration"], strict=True))
    label = f"Visible reference  {readable(case['truth'])}   ·   Exact XYZ  {world}   ·   {case['fraction']:.0%} of kept tile samples from this block"
    draw.text((MARGIN, 92), label, fill=SUBTLE, font=font(20))

    preview = photograph.resize((700, 438), Image.Resampling.LANCZOS)
    mark(ImageDraw.Draw(preview), quad, np.zeros(2), 700 / photograph.width)
    page.paste(preview, (MARGIN, 154))
    draw.text((MARGIN, 123), "Original screenshot", fill=TEXT, font=font(20, True))

    bounds = inside_bounds(quad, photograph)
    local = photograph.crop(bounds)
    factor = min(498 / local.width, 438 / local.height)
    close = local.resize((round(local.width * factor), round(local.height * factor)), Image.Resampling.NEAREST)
    mark(ImageDraw.Draw(close), quad, np.array(bounds[:2]), factor)
    page.paste(close, (748 + (498 - close.width) // 2, 154 + (438 - close.height) // 2))
    draw.text((748, 123), "Original pixels around chart quadrilateral", fill=TEXT, font=font(20, True))
    draw.line((MARGIN, 626, 1246, 626), fill="#c9c7c0", width=1)

    valid = (sample >= 0).all(-1)
    x, y = sample[valid].T
    grid = np.full((GRID * GRID, 3), 110, dtype=np.uint8)
    grid[valid] = np.asarray(photograph)[y, x]
    tile(page, (MARGIN, 677), grid.reshape(GRID, GRID, 3))
    draw.text((MARGIN, 640), "Straightened crop", fill=TEXT, font=font(17, True))
    draw.text((MARGIN, 830), "RGB source samples", fill=SUBTLE, font=font(16))
    matches = record["chart"]["full"]["matches"]["closed"]
    methods = (("Spatial RGB", "rgb_common"), ("Grayscale + edges", "pattern"),
               ("Spatial chroma", "chroma"), ("Pattern then color", "pattern_then_chroma"))
    names = {}
    for j, (caption, method) in enumerate(methods, 1):
        arm = matches[method]
        x0 = MARGIN + j * 203
        sprite_index, rotation = arm["sprite"][0]
        variant = sprites[sprite_index]
        if rotation >= 4:
            variant = variant[:, ::-1]
        variant = np.rot90(variant, rotation % 4)
        tile(page, (x0, 677), variant)
        draw.text((x0, 640), caption, fill=TEXT, font=font(17, True))
        name_of_id = arm["top"][0]
        draw.text((x0, 830), readable(name_of_id), fill=STRONG if name_of_id == case["truth"] else WEAK, font=font(16))
        names[method] = {"chosen": name_of_id, "sprite": with_poses[sprite_index]["id"], "rotation": rotation}

    x0 = MARGIN + 5 * 203
    draw.text((x0, 640), "Learned winner", fill=TEXT, font=font(17, True))
    draw.text((x0, 830), readable(record["learned"][0]),
              fill=STRONG if record["learned"][0] == case["truth"] else WEAK, font=font(16))
    draw.text((x0, 676), "ID from the original\nwinning patch", fill=SUBTLE, font=font(17), spacing=6)
    chooser = case.get("chooser")
    if chooser is not None:
        decision = f"Archived chart  {readable(chooser['archive'])}   ·   Frozen chooser  {readable(chooser['logistic'])}"
        draw.text((MARGIN, 875), decision, fill=TEXT, font=font(19, True))
    page.save(target, quality=92, subsampling=0)
    return dict(frame=name, relative_xyz=record["xyz"], exact_xyz=world, evidence_xy=record["evidence_xy"],
                chart=record["chart"]["id"], chart_uv=record["chart"]["uv"], source_quad=quad.tolist(),
                crop_index=case["index"], visible_block_id=case["truth"], crop_own_fraction=case["fraction"],
                learned=record["learned"][0], atlas=names, panel=target.name, kind=case["kind"],
                **({"chooser": chooser} if chooser is not None else {}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=OUT)
    args = parser.parse_args()
    source = read(args.run / "source-receipt.json")
    scores = read(args.run / "scores.json")
    ranked = choose_cases(args.run, source, scores)
    atlas, sprites = load_atlas_graphics(source)
    out = args.run / "material-panels"
    out.mkdir(exist_ok=True)
    rows = []
    for index, case in enumerate(ranked, 1):
        target = out / f"{index:02d}-{case['id']}-material.jpg"
        rows.append(render(case, args.run, source, atlas, sprites, target))
    write(out / "examples.json", dict(examples=rows, dispositions=Counter(row["kind"] for row in rows)))
    print(f"Rendered {len(rows)} matched source and atlas sprite panels to {out}")


if __name__ == "__main__":
    main()
