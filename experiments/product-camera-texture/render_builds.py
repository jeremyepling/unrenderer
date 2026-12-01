"""Render all emitted voxels at shared orthographic scale and count adjacent voxel pairs."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from training.dataset import frame


def read(path):
    return json.loads(path.read_bytes())


def neighbors(points):
    edges = set()
    for p in points:
        for axis in range(3):
            q = list(p)
            q[axis] += 1
            if tuple(q) in points:
                edges.add((p, axis))
    return edges


def coordinates(build, shift):
    return {tuple(a + b for a, b in zip(row["xyz"], shift)): row["block_id"] for row in build["blocks"]}


def colors(atlas, names):
    manifest = read(atlas / "atlas.json")
    result = {}
    with Image.open(atlas / "atlas.png") as sheet:
        for name in names:
            matches = [t for t in manifest["textures"] if name in t["face_blocks"]]
            if matches:
                sprite = min(matches, key=lambda t: (t["id"].split("/")[-1] != name.split(":")[-1], t["id"]))
                x, y, w, h = sprite["rect"]
                rgb = sheet.crop((x,y,x+w,y+h)).convert("RGB").resize((1,1), Image.Resampling.BOX)
                result[name] = np.array(rgb.getpixel((0,0)))
            else:
                result[name] = np.array([165,165,165])
    return result


SIGNS = np.array([[0,0,0],[1,0,0],[1,1,0],[0,1,0],[0,0,1],[1,0,1],[1,1,1],[0,1,1]])
FACES = [(0,-1,[0,3,7,4]),(0,1,[1,5,6,2]),(1,-1,[0,4,5,1]),
         (1,1,[3,2,6,7]),(2,-1,[0,1,2,3]),(2,1,[4,7,6,5])]
CELL = (456,275)


def draw_views(models, direction, palette):
    outward = np.asarray(direction) / np.linalg.norm(direction)
    right = np.cross([0,1,0],outward)
    right /= np.linalg.norm(right)
    vertical = np.cross(outward, right)
    basis = np.stack([right, -vertical], axis=1)
    union = np.asarray(list(set.union(*(set(m) for m in models))))
    origin = union.mean(0)
    pts = ((union-origin)[:,None,:] + SIGNS) @ basis
    low, high = pts.min((0,1)), pts.max((0,1))
    scale = min((np.array(CELL)-16)/(high-low))
    center = (low+high)/2
    images = []
    for model in models:
        im = Image.new("RGB",CELL,"#e9eef4")
        draw = ImageDraw.Draw(im)
        for p in sorted(model,key=lambda p: np.dot(np.asarray(p)-origin,outward)):
            xy = (((np.asarray(p)-origin+SIGNS) @ basis)-center)*scale + np.array(CELL)/2
            for axis,sign,corners in FACES:
                if outward[axis]*sign <= 1e-7:
                    continue
                near = list(p)
                near[axis] += sign
                if tuple(near) in model:
                    continue
                rgb = tuple((palette[model[p]] * (0.78,1.06,0.91)[axis]).clip(0,255).astype(int))
                polygon = [tuple(xy[i]) for i in corners]
                draw.polygon(polygon, fill=rgb, outline=tuple(int(v*.8) for v in rgb))
        images.append(im)
    return images


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("root","atlas","cohort","rgb-builds","challenger-builds","rows","out"):
        cli.add_argument("--"+name,required=True,type=Path)
    cli.add_argument("--examples",nargs="+",required=True)
    args = cli.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    refs = {f["id"]:f for f in read(args.cohort)["frames"]}
    metrics = []
    for row in read(args.rows):
        key = row["id"]
        entry = dict(refs[key],frame_sha256=row["frame_sha256"])
        rgb, _, visible = frame(args.root,entry,entry["split"])
        truth = {tuple(b["xyz_world"]): b["block_id"] for b in visible.values()}
        models = [truth]
        for method, base in (("rgb",args.rgb_builds),("challenger",args.challenger_builds)):
            models.append(coordinates(read(base / (key+".json")),row[method]["registration"]))
        edge_sets = [neighbors(m) for m in models]
        metrics.append(dict(id=key,truth=len(edge_sets[0]),**{method:dict(
            matches=len(edge_sets[0]&edges),predicted=len(edges)) for method,edges in zip(("rgb","challenger"),edge_sets[1:])}))
        if key not in args.examples:
            continue
        palette = colors(args.atlas,set.union(*(set(m.values()) for m in models)))
        rotation = np.array(read(rgb.parent / "labels.json")["camera"]["world_to_camera_rotation"])
        front = -rotation[2]
        side = front*.58 + rotation[0]*.83 + np.array([0,.24,0])
        width,height = CELL
        canvas = Image.new("RGB",(width*3,2*height+218),"white")
        draw = ImageDraw.Draw(canvas)
        title_font = ImageFont.truetype("C:/Windows/Fonts/segoeuib.ttf",20)
        label = ImageFont.truetype("C:/Windows/Fonts/segoeui.ttf",16)
        with Image.open(rgb) as photo:
            photo.thumbnail((300,165))
            canvas.paste(photo,(10,5))
        draw.text((300,12),key,font=title_font,fill="black")
        draw.text((300,47),"All emitted blocks shown at shared scale. Approximate material colors.",font=label,fill="black")
        draw.text((300,76),"Upper row: from the screenshot direction. Lower row: turned to expose depth.",font=label,fill="black")
        for col,heading in enumerate(("Visible reference","Saved RGB","Camera + texture scale")):
            draw.text((col*width+10,172),heading,font=title_font,fill="black")
        for r,direction in enumerate((front,side)):
            for col,im in enumerate(draw_views(models,direction,palette)):
                canvas.paste(im,(col*width,205+r*(height+3)))
        canvas.save(args.out / (key+".jpg"),quality=92)
    (args.out/"adjacency.json").write_text(json.dumps(metrics,indent=2))


if __name__=="__main__":
    main()
