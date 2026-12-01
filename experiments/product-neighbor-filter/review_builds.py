"""Audit fixed screenshot landmarks and draw the unfiltered and filtered builds."""
import argparse
from itertools import groupby, product
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "product-camera-texture"))
from render_builds import CELL, colors, coordinates, draw_views, read
from training.dataset import digest, frame


def near_hits(points, camera, xs, ys):
    """Nearest ray-box intersection in forward-depth units for a small pixel window."""
    k = np.asarray(camera["K"])
    rotation = np.asarray(camera["world_to_camera_rotation"])
    eye = np.asarray(camera["eye_world"])
    xx, yy = np.meshgrid((xs + .5 - k[0, 2]) / k[0, 0], (ys + .5 - k[1, 2]) / k[1, 1])
    rays = np.stack((xx, yy, np.ones_like(xx)), axis=-1).reshape(-1, 3) @ rotation
    inv = 1 / np.where(abs(rays) > 1e-14, rays, 1e-14)
    result = np.full(len(inv), np.inf)
    for point in points:
        lo = (np.asarray(point) - eye)
        a = lo * inv
        b = (lo + 1) * inv
        near = np.maximum(.05, np.minimum(a, b).max(axis=-1))
        far = np.maximum(a, b).min(axis=-1)
        np.minimum(result, np.where(near <= far, near, np.inf), out=result)
    return result.reshape(len(ys), len(xs))


def inspect_landmarks(boxes, owners, depth, visible, camera, builds):
    checked = {}
    for name, box in boxes["pillars"].items():
        x0, y0, x1, y1 = (v * 2 for v in box)
        ids = np.unique(owners[y0:y1, x0:x1])
        region = {tuple(visible[int(i)]["xyz_world"]) for i in ids if i}
        checked[name] = dict(kind="pillar", reference_blocks=len(region),
                             retained={arm: len(region & model.keys()) for arm, model in builds.items()})
    for name, box in boxes["openings"].items():
        x0, y0, x1, y1 = (v * 2 for v in box)
        xs = np.arange(x0 + 2, x1, 4)
        ys = np.arange(y0 + 2, y1, 4)
        reference = depth[np.ix_(ys, xs)]
        foreground = owners[np.ix_(ys, xs)] > 0
        limit = np.where(foreground, reference - .5, np.inf)
        checked[name] = dict(kind="opening", samples=int(limit.size), blocked={
            arm: int((near_hits(model, camera, xs, ys) < limit).sum()) for arm, model in builds.items()
        })
    return checked


def inspect_cells(boxes, world, reference, outputs):
    def cells(box):
        return set(product(*(range(start, stop + 1) for start, stop in zip(box[:3], box[3:]))))

    pillars, openings = {}, {}
    for name, box in boxes["pillar_cells"].items():
        target = cells(box)
        if target - reference.keys():
            raise ValueError(f"Expected every audited pillar cell to be visible: {name}")
        pillars[name] = {"reference_blocks": len(target), "arms": {}}
        for arm, build in outputs.items():
            ys = sorted(p[1] for p in target & build.keys())
            longest = max((len(list(run)) for _, run in groupby(enumerate(ys), key=lambda pair: pair[1] - pair[0])),
                          default=0)
            pillars[name]["arms"][arm] = dict(kept=len(ys), longest_vertical_run=longest)
    for name, box in boxes["opening_cells"].items():
        region = cells(box)
        if region & world:
            raise ValueError(f"Expected every audited front-gap cell to be empty: {name}")
        openings[name] = dict(reference_air=len(region),
                              filled={arm: len(region & b.keys()) for arm, b in outputs.items()})
    return dict(pillars=pillars, front_gaps=openings)


def sheet(name, rgb, camera, models, atlas, out):
    palette = colors(atlas, set.union(*(set(m.values()) for m in models)))
    rotation = np.array(camera["world_to_camera_rotation"])
    front = -rotation[2]
    side = front * .58 + rotation[0] * .83 + np.array([0, .24, 0])
    width, height = CELL
    title = ImageFont.truetype("C:/Windows/Fonts/segoeuib.ttf", 20)
    label = ImageFont.truetype("C:/Windows/Fonts/segoeui.ttf", 16)
    canvas = Image.new("RGB", (width * 3, 2 * height + 218), "white")
    draw = ImageDraw.Draw(canvas)
    with Image.open(rgb) as photo:
        photo.thumbnail((300, 165))
        canvas.paste(photo, (10, 5))
    draw.text((295, 12), name, font=title, fill="black")
    draw.text((295, 46), "Same scale and alignment. All emitted blocks are included.", font=label, fill="black")
    draw.text((295, 74), "Top row from the screenshot direction. Bottom row turned to show depth.", font=label, fill="black")
    for col, heading in enumerate(("Visible reference", "Camera + texture before", "After face and edge filtering")):
        draw.text((col * width + 10, 172), heading, font=title, fill="black")
    for r, direction in enumerate((front, side)):
        for col, image in enumerate(draw_views(models, direction, palette)):
            canvas.paste(image, (col * width, 205 + r * (height + 3)))
    canvas.save(out, quality=92)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "atlas", "snapshot", "parent-scores", "before", "candidates", "out"):
        cli.add_argument("--" + key, type=Path, required=True)
    cli.add_argument("--examples", nargs="*", default=[])
    args = cli.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    landmarks = read(Path(__file__).with_name("landmarks.json"))
    wanted = set(landmarks) | set(args.examples)
    entries = {row["id"]: row for row in read(args.snapshot)["frames"]}
    shifts = {row["id"]: row["scores"]["ordinary"]["wide_multiplier"]["registration"]
              for row in read(args.parent_scores)["frames"]}
    results = {}
    for name in sorted(wanted):
        entry = entries[name]
        rgb, owners, visible = frame(args.root, entry, entry["split"])
        camera = read(rgb.parent / "labels.json")["camera"]
        reference = {tuple(block["xyz_world"]): block["block_id"] for block in visible.values()}
        outputs = {}
        sources = dict(before=args.before, confidence=args.candidates / "confidence",
                       support=args.candidates / "support", adjacency=args.candidates / "adjacency",
                       face_edges=args.candidates / "local_face")
        for method, folder in sources.items():
            outputs[method] = coordinates(read(folder / (name + ".json")), shifts[name])
        if name in landmarks:
            with np.load(rgb.parent / "labels.npz", allow_pickle=False) as arrays:
                rays = inspect_landmarks(landmarks[name], owners, arrays["depth_z"],
                                                   visible, camera, dict(reference=reference, **outputs))
            world_path = rgb.parent / "world-readback.json"
            if digest(world_path) != entry["files"]["world-readback.json"]:
                raise ValueError(f"World readback changed for {name}")
            world = {tuple(row[axis] for axis in "xyz") for row in read(world_path)}
            results[name] = dict(
                cells=inspect_cells(landmarks[name], world, reference, outputs), screenshot_windows=rays)
        sheet(name, rgb, camera, [reference, outputs["before"], outputs["face_edges"]], args.atlas,
              args.out / (name + ".jpg"))
    (args.out / "landmark-scores.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
