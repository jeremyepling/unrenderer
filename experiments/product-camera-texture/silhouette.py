"""Score registered rendered silhouettes on a 4-pixel grid in the source view."""
import argparse
import json
from pathlib import Path

import numpy as np

from training.dataset import frame
from render_builds import SIGNS, coordinates, read


def silhouette(points, camera, stride):
    width, height = camera["image_size"]
    rotation = np.asarray(camera["world_to_camera_rotation"])
    eye = np.asarray(camera["eye_world"])
    k = np.asarray(camera["K"])
    # Use native raster pixel centers at columns and rows 2, 6, 10, ...
    sx = np.arange(stride//2,width,stride)+0.5
    sy = np.arange(stride//2,height,stride)+0.5
    gx,gy = np.meshgrid((sx-k[0,2])/k[0,0],(sy-k[1,2])/k[1,1])
    rays = np.stack([gx,gy,np.ones_like(gx)],axis=2) @ rotation
    inverse = 1/np.where(np.abs(rays)>1e-14,rays,1e-14)
    mask = np.zeros(gx.shape,dtype=bool)
    for point in points:
        lo = np.asarray(point)-eye
        corners = (lo+SIGNS) @ rotation.T
        if corners[:,2].max() < .05:
            continue
        if corners[:,2].min() < .05:
            x0,x1,y0,y1=0,len(sx),0,len(sy)
        else:
            uv = (corners[:,:2]/corners[:,2,None])*[k[0,0],k[1,1]] + [k[0,2],k[1,2]]
            x0,x1 = sx.searchsorted([uv[:,0].min()-1e-6,uv[:,0].max()+1e-6])
            y0,y1 = sy.searchsorted([uv[:,1].min()-1e-6,uv[:,1].max()+1e-6])
        if x0==x1 or y0==y1:
            continue
        window = mask[y0:y1,x0:x1]
        if window.all():
            continue
        direction = inverse[y0:y1,x0:x1]
        lower = direction*lo
        upper = direction*(lo+1)
        near = np.maximum(.05,np.minimum(lower,upper).max(axis=-1))
        far = np.maximum(lower,upper).min(axis=-1)
        window |= near <= far
    return mask


def counts(mask, target):
    return dict(intersection=int((mask&target).sum()),union=int((mask|target).sum()))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ("root","rows","rgb-builds","challenger-builds","cohort","out"):
        p.add_argument("--"+arg,type=Path,required=True)
    args=p.parse_args()
    captures={r["id"]:r for r in read(args.cohort)["frames"]}
    result=[]
    for row in read(args.rows):
        name=row["id"]
        e=dict(captures[name],frame_sha256=row["frame_sha256"])
        rgb, owners, visible=frame(args.root,e,e["split"])
        camera=read(rgb.parent/"labels.json")["camera"]
        target=owners[2::4,2::4]>0
        truth={tuple(b["xyz_world"]) for b in visible.values()}
        case=dict(id=name,reference=counts(silhouette(truth,camera,4),target))
        for method,base in (("rgb",args.rgb_builds),("challenger",args.challenger_builds)):
            blocks=coordinates(read(base/(name+".json")),row[method]["registration"])
            case[method]=counts(silhouette(blocks,camera,4),target)
        result.append(case)
    args.out.write_text(json.dumps(result,indent=2))


if __name__=="__main__":
    main()
