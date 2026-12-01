"""Render the same fixed build before and after atlas naming, using atlas texels."""
import argparse
from collections import defaultdict
import gzip
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "product-camera-texture"))
from render_builds import FACES, SIGNS, coordinates, read
from training.dataset import digest, frame


VIEW_SIZE = (568, 322)
DIRECTIONS = {(-1, 0): "west", (1, 0): "east", (-1, 1): "down", (1, 1): "up",
              (-1, 2): "north", (1, 2): "south"}


class Textures:
    def __init__(self, directory):
        atlas = read(directory / "atlas.json")
        atlas_path = directory / "atlas.png"
        if digest(atlas_path) != atlas["atlas_sha256"]:
            raise ValueError("Review requires the pinned atlas")
        index = read(directory / "placement-index.json")
        if index["atlas_sha256"] != atlas["atlas_sha256"]:
            raise ValueError("Atlas and face lookup differ")
        metadata = {row["id"].split("/")[-1]: row for row in atlas["textures"] if row["face_blocks"]}
        self.choose = defaultdict(list)
        by_block = defaultdict(list)
        for row in metadata.values():
            for block in row["face_blocks"]:
                by_block[block.removeprefix("minecraft:")].append(row)
        for direction, assets in index["choices"].items():
            for sprite, blocks in assets.items():
                if sprite not in metadata:
                    continue
                for block in blocks:
                    self.choose[direction, block].append(metadata[sprite])
        self.generic = by_block
        self.tiles = {}
        self.atlas = Image.open(atlas_path).convert("RGB")

    def texture(self, block, direction):
        key = direction, block.removeprefix("minecraft:")
        if key not in self.tiles:
            suffix = key[1]
            options = self.choose[key] or self.generic[suffix]
            if options:
                def priority(row):
                    name = row["id"].split("/")[-1]
                    return (name != suffix, name != suffix + ("_top" if direction=="up" else "_side"), name)
                sprite = min(options, key=priority)
                x, y, w, h = sprite["rect"]
                tile = self.atlas.crop((x,y,x+w,y+h)).resize((16,16), Image.Resampling.NEAREST)
                self.tiles[key] = np.asarray(tile)
            else:
                self.tiles[key] = np.full((16,16,3),156,dtype=np.uint8)
        return self.tiles[key]


def face(image, points, tex, shade):
    x0,y0=np.maximum(np.floor(points.min(0)).astype(int),0)
    x1,y1=np.minimum(np.ceil(points.max(0)).astype(int), image.shape[1::-1])
    if x0 >= x1 or y0 >= y1:
        return
    transform = np.stack([points[1]-points[0], points[-1]-points[0]],axis=1)
    if abs(np.linalg.det(transform)) < 1e-8:
        return
    px, py = np.meshgrid(np.arange(x0,x1)+.5,np.arange(y0,y1)+.5)
    texel = (np.stack((px,py),-1)-points[0]) @ np.linalg.inv(transform).T
    covered = ((texel >= 0)&(texel < 1)).all(-1)
    tx,ty = (texel[covered]*16).astype(int).T
    image[y0:y1,x0:x1][covered] = np.clip(tex[ty,tx] * shade, 0,255).astype(np.uint8)


def scenes(models, direction, atlas):
    outward = np.asarray(direction) / np.linalg.norm(direction)
    horizontal = np.cross([0,1,0],outward)
    horizontal /= np.linalg.norm(horizontal)
    vertical = np.cross(outward,horizontal)
    basis = np.stack([horizontal,-vertical],axis=1)
    universe = np.asarray(list(set.union(*(set(m) for m in models))))
    center = universe.mean(0)
    extents = ((universe-center)[:,None,:]+SIGNS) @ basis
    low, high = extents.min((0,1)), extents.max((0,1))
    scale = min((np.asarray(VIEW_SIZE)-18)/(high-low))
    origin = (high+low)/2
    for model in models:
        image = np.empty((VIEW_SIZE[1],VIEW_SIZE[0],3),dtype=np.uint8)
        image[:] = [223,234,247]
        order = sorted(model,key=lambda xyz:(np.dot(np.asarray(xyz)-center,outward),xyz))
        for xyz in order:
            v = ((np.asarray(xyz)-center+SIGNS) @ basis - origin)*scale + np.array(VIEW_SIZE)/2
            for axis,direction,corners in FACES:
                if outward[axis]*direction <= 1e-7:
                    continue
                adjacent = list(xyz)
                adjacent[axis] += direction
                if tuple(adjacent) in model:
                    continue
                arr = atlas.texture(model[xyz],DIRECTIONS[direction,axis])
                if axis != 1:
                    upper = sorted((i for i in corners if SIGNS[i, 1]), key=lambda i: v[i, 0])
                    lower = sorted((i for i in corners if not SIGNS[i, 1]), key=lambda i: v[i, 0], reverse=True)
                    corners = upper + lower
                face(image,v[corners],arr,(.80,1.,.89)[axis])
        yield Image.fromarray(image)


def draw(rgb, camera, models, atlas, ids, counts, file):
    w, h = VIEW_SIZE
    sheet = Image.new("RGB",(w*3,2*h+210),"white")
    canvas = ImageDraw.Draw(sheet)
    font = ImageFont.truetype("C:/Windows/Fonts/segoeuib.ttf",21)
    text = ImageFont.truetype("C:/Windows/Fonts/segoeui.ttf",18)
    with Image.open(rgb) as im:
        im.thumbnail((266,164))
        sheet.paste(im,(10,8))
    canvas.text((290,14),ids,font=font,fill="black")
    canvas.text((290,49),counts,font=text,fill="black")
    canvas.text((290,77),"Atlas textures shown on simplified cubes. Left column is the photographed reference.",font=text,fill="black")
    canvas.text((290,105),"Middle and right use the same positions and alignment.",font=text,fill="black")
    rotation = np.asarray(camera["world_to_camera_rotation"])
    front = -rotation[2]
    side = .58*front + .83*rotation[0] + np.array([0,.24,0])
    for col,title in enumerate(("Visible reference","Saved learned IDs","Pattern + color, with RGB fallback")):
        canvas.text((col*w+10,170),title,font=font,fill="black")
    for row,d in enumerate((front,side)):
        for col,image in enumerate(scenes(models,d,atlas)):
            sheet.paste(image,(col*w,202+row*(h+3)))
    sheet.save(file,quality=93)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root","snapshot","geometry-scores","builds","material","atlas","out"):
        parser.add_argument("--"+name,type=Path,required=True)
    parser.add_argument("--examples",nargs="+",required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    atlas = Textures(args.atlas)
    source = {e["id"]:e for e in read(args.material / "source-receipt.json")["frames"]}
    geometry = {e["id"]:e for e in read(args.geometry_scores)["frames"]}
    panels = {e["id"]:e for e in read(args.snapshot)["frames"]}
    for name in args.examples:
        capture = panels[name]
        rgb,_,visible = frame(args.root,capture,capture["split"])
        truth = {tuple(b["xyz_world"]):b["block_id"] for b in visible.values()}
        shift = geometry[name]["scores"]["ordinary"]["wide_multiplier"]["registration"]
        build_path = args.builds / (name + ".json")
        choices_path = args.material / (name + ".json.gz")
        if (digest(build_path),digest(choices_path)) != (source[name]["build_sha256"],source[name]["sha256"]):
            raise ValueError("Inputs differ from fixed source")
        baseline = read(build_path)
        before = coordinates(baseline,shift)
        after = {}
        with gzip.open(choices_path,"rt",encoding="utf-8") as stream:
            for line in stream:
                row = json.loads(line)
                position = tuple(a+b for a,b in zip(row["xyz"],shift,strict=True))
                after[position] = row["predictions"]["closed_pattern"]
        if before.keys() != after.keys():
            raise ValueError("Naming altered geometry")
        camera = read(rgb.parent/"labels.json")["camera"]
        old_hit,new_hit = (sum(b == truth.get(p) for p,b in result.items()) for result in (before,after))
        detail = f"Exact material at a correct position: {old_hit} to {new_hit}. Geometry is identical."
        file = args.out/(name+".jpg")
        draw(rgb,camera,[truth,before,after],atlas,name,detail,file)
        print(file,flush=True)


if __name__=="__main__":
    main()
