"""Scoring-only audit of unsupported output positions at the saved alignment."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from training.dataset import digest, frame


def read(path):
    return json.loads(path.read_bytes())


def classify(extras, world, owners, depth, camera):
    hidden = [p for p in extras if p in world]
    empty = [p for p in extras if p not in world]
    counts = Counter(hidden_world_block=len(hidden), empty_world=len(empty))
    if not empty:
        return counts
    intrinsic = np.asarray(camera["K"])
    rotation = np.asarray(camera["world_to_camera_rotation"])
    eye = np.asarray(camera["eye_world"])
    lo = np.asarray(empty,dtype=float)-eye
    centers = (lo+.5) @ rotation.T
    valid_z = centers[:,2] > .05
    visible = centers[valid_z] @ intrinsic.T
    xy = visible[:,:2] / visible[:,2,None]
    in_frame = ((xy>=0)&(xy<np.array(owners.shape[::-1]))).all(1)
    counts["empty_center_outside"] = int(len(empty)-in_frame.sum())
    x,y = np.floor(xy[in_frame]).astype(int).T
    sky = owners[y,x] == 0
    counts["empty_center_on_background"] = int(sky.sum())
    p = np.c_[x+.5,y+.5,np.ones(len(x))]
    rays = (p @ np.linalg.inv(intrinsic).T) @ rotation
    reciprocal = 1 / np.where(abs(rays)>1e-12,rays,1e-12)
    lower = reciprocal*lo[valid_z][in_frame]
    higher = reciprocal*(lo[valid_z][in_frame]+1)
    near = np.minimum(lower,higher).max(1)
    far = np.maximum(lower,higher).min(1)
    hit = (near <= far) & (far > 0)
    reference = depth[y,x]
    entirely_before = hit & ~sky & (far < reference-.5)
    counts["empty_center_ray_entirely_in_front"] = int(entirely_before.sum())
    counts["empty_center_ray_intersecting_or_behind_surface"] = int((~sky & ~entirely_before).sum())
    return counts


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("root","prior","opening","out"):
        cli.add_argument("--"+key,type=Path,required=True)
    args = cli.parse_args()
    entries = read(args.prior/"panel.json")["frames"]
    control = {row["id"]:row for row in read(args.prior/"scores.json")["frames"]}
    staged = {row["id"]:row for row in read(args.opening/"source-receipt.json")["frames"]}
    rows=[]
    for entry in entries:
        name=entry["id"]
        rgb,owners,visible=frame(args.root,entry,entry["split"])
        truth={tuple(b["xyz_world"]) for b in visible.values()}
        labels=read(rgb.parent/"labels.json")
        with np.load(rgb.parent/"labels.npz",allow_pickle=False) as data:
            depth=data["depth_z"]
        world_path=rgb.parent/"world-readback.json"
        if digest(world_path)!=entry["files"]["world-readback.json"]:
            raise ValueError("World readback changed")
        world={tuple(b[axis] for axis in "xyz") for b in read(world_path)}
        if truth-world:
            raise ValueError(f"Visible coordinates absent from source-world readback: {name}")
        shift=control[name]["scores"]["ordinary"]["wide_multiplier"]["registration"]
        scored={}
        paths=dict(parent=args.prior/"builds/wide_multiplier"/(name+".json"),
                   adjacency=args.opening/"adjacency"/(name+".json"), depth_soft=args.opening/"depth_soft"/(name+".json"))
        if digest(paths["parent"])!=staged[name]["parent_sha256"]:
            raise ValueError("Parent source build changed")
        for arm in ("adjacency","depth_soft"):
            if digest(paths[arm])!=staged[name]["arms"][arm]["sha256"]:
                raise ValueError("Filtered source build changed")
        for arm,path in paths.items():
            points={tuple(a+b for a,b in zip(row["xyz"],shift,strict=True)) for row in read(path)["blocks"]}
            extras=points-truth
            result=classify(extras,world,owners,depth,labels["camera"])
            if result["hidden_world_block"]+result["empty_world"]!=len(extras):
                raise ValueError("Extra-voxel classification left gaps")
            scored[arm]=dict(result,extras=len(extras))
        rows.append(dict(id=name,fit_seen=control[name]["fit_family_overlap"],scores=scored))
    groups={}
    for group,values in (("all",rows),("fit_disjoint",[r for r in rows if not r["fit_seen"]])):
        groups[group]={arm:sum((Counter(row["scores"][arm]) for row in values),Counter()) for arm in rows[0]["scores"]}
    result=dict(policy="Reference-only audit using capture camera and world geometry. Extra output means absent "
                       "from visible target at the fixed build shift. World-empty is relative to the captured build. "
                       "Projected-center ray categories describe visibility evidence and do not scan the full cube.",
                snapshot_sha256=digest(args.prior/"panel.json"),code_sha256=digest(Path(__file__)),frames=rows,groups=groups)
    args.out.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(groups,indent=2),flush=True)


if __name__=="__main__":
    main()
