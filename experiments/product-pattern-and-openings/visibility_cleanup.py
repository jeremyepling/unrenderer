"""Rank block candidates by support from their first-visible source projections."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import torch

from opening_filter import candidate_ranks, output_order, ray_windows, subset
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"product-neighbor-filter"))
from neighbor_filter import CAMERA_RUN, DATASET_ROOT, PREVIOUS_RUN, load_source_model, replay, serialize
from evaluation.depth_prior_pilot import fixed_score
from training.dataset import digest, frame


WORKSPACE=Path(__file__).resolve().parents[4]
OUT=WORKSPACE/"unrenderer/runs/product-pattern-and-openings-36"
ARMS=("adjacency","visible_owner","hidden_penalty","combined")


def read(path):
    return json.loads(path.read_bytes())


def projection_stats(candidates,rotation,intrinsic,rays):
    # The cubes have disjoint interiors, so the nearest positive exit is also
    # the first volume on each ray. Adjacent boundary ties use candidate order.
    depth=np.full(candidates.owners.shape,np.inf)
    first=np.full(candidates.owners.shape,-1,dtype=int)
    raster_count=np.zeros(len(candidates.xyz),dtype=int)
    for index,window,hit,exit_ in ray_windows(candidates.xyz,candidates.anchor,rotation,intrinsic,rays):
        update=hit & (exit_<depth[window])
        depth[window][update]=exit_[update]
        first[window][update]=index
        raster_count[index]=int(hit.sum())
    foreground=first>=0
    count=np.bincount(first[foreground],minlength=len(candidates.xyz))
    matches=foreground & (first==candidates.owners)
    own=np.bincount(first[matches],minlength=len(candidates.xyz))
    return raster_count,count,own


@torch.inference_mode()
def stage(args):
    started=perf_counter()
    torch.set_num_threads(1)
    frozen=load_source_model(args.camera_run)
    intrinsic=np.asarray(frozen[2]["intrinsic"])
    panel_path=args.prior/"panel.json"
    panel=read(panel_path)
    cache=args.prior/"charts"
    cache_path=cache/"receipt.json"
    receipt=read(cache_path)
    if not receipt["complete"] or receipt["snapshot_sha256"]!=digest(panel_path):
        raise ValueError("Pinned chart data is incomplete")
    cached={r["id"]:r for r in receipt["frames"]}
    for arm in ARMS:
        (args.out/arm).mkdir(parents=True,exist_ok=False)
    rows=[]
    for entry in panel["frames"]:
        name=entry["id"]
        if entry["split"] not in ("train", "validation") or Path(name).name != name:
            raise ValueError("Only nonsealed capture IDs are eligible")
        rgb=args.root/"frames"/name/"rgb.png"
        build,centers,confidence,valid,_,rotation,rays,_=replay(rgb,entry["files"]["rgb.png"],cached[name],cache,frozen)
        arms = args.prior / "builds"
        parent = arms / "wide_multiplier" if (arms / "wide_multiplier").is_dir() else arms / "multiplier"
        if json.loads(serialize(build)) != read(parent / (name + ".json")):
            raise ValueError(f"Original source build did not reproduce on {name}")
        candidates=candidate_ranks(build,centers,confidence,valid)
        sampled,first,own=projection_stats(candidates,rotation,intrinsic,rays)
        owner_fraction=own/np.maximum(1,candidates.support)
        # Saturate the reward for a single strong region; thin structures are
        # eligible even when they have fewer projected cells than a wall.
        owner_reward=.90*np.sqrt(np.clip(owner_fraction,0,1))
        hidden=.70*((sampled>=6) & (first<=.10*sampled))
        by_arm={"adjacency":candidates.adjacency,
                "visible_owner":candidates.adjacency+owner_reward,
                "hidden_penalty":candidates.adjacency-hidden,
                "combined":candidates.adjacency+owner_reward-hidden}
        hashes={}
        for arm,rating in by_arm.items():
            choice=output_order(candidates.xyz,candidates.material_score,rating)
            selected=subset(build,choice,candidates.budget)
            dst=args.out/arm/(name+".json")
            dst.write_bytes(serialize(selected))
            hashes[arm]=digest(dst)
        rows.append(dict(id=name,hashes=hashes,budget=candidates.budget,zero_projected=int((sampled==0).sum()),
                         candidate_count=len(candidates.xyz),hidden_count=int((hidden>0).sum()),
                         own_visible_candidates=int((own>0).sum())))
    result=dict(frames=rows,panel_sha256=digest(panel_path),cache_sha256=digest(cache_path),
                code_sha256=digest(Path(__file__)),device="CPU",elapsed=perf_counter()-started,
                policy="Matched 80% budgets. Boost by verified pixel agreement with the frontmost candidate. "
                       "Separately penalize projected cubes almost completely hidden by other candidates.")
    (args.out/"source.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")


def score(args):
    path=args.out/"source.json"
    frozen=read(path)
    candidates={r["id"]:r for r in frozen["frames"]}
    before={r["id"]:r for r in read(args.prior/"scores.json")["frames"]}
    panel=args.prior/"panel.json"
    if digest(panel)!=frozen["panel_sha256"]:
        raise ValueError("Panel changed since source staging")
    rows=[]
    for entry in read(panel)["frames"]:
        name=entry["id"]
        reference=before[name]
        parent=reference["scores"]["ordinary"]["wide_multiplier"] if "scores" in reference else reference["multiplier"]
        _,owners,visible=frame(args.root,entry,entry["split"])
        truth={tuple(b["xyz_world"]):b["block_id"] for b in visible.values()}
        evaluated={}
        for arm in ARMS:
            output=args.out/arm/(name+".json")
            if digest(output)!=candidates[name]["hashes"][arm]:
                raise ValueError(f"Staged build changed for {arm}/{name}")
            build=read(output)
            if len(build["blocks"])!=candidates[name]["budget"]:
                raise ValueError("Output budget changed")
            values=fixed_score(entry,build,owners,visible,truth,parent["registration"])
            evaluated[arm]={k:values[k] for k in ("correct","correct_id","own","own_id","extras")}
        rows.append(dict(id=name,fit_seen=reference.get("fit_family_overlap",False),visible=len(truth),scores=evaluated))
    groups={g:{arm:dict(sum((Counter(row["scores"][arm]) for row in frames),Counter())) for arm in ARMS}
            for g,frames in (("all",rows),("fit_disjoint",[r for r in rows if not r["fit_seen"]]))}
    result=dict(groups=groups,source_sha256=digest(path),frames=rows)
    (args.out/"scores.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(groups,indent=2),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("stage","score"))
    for field,val in (("root",DATASET_ROOT),("prior",PREVIOUS_RUN),("camera-run",CAMERA_RUN),("out",OUT/"visibility")):
        parser.add_argument("--"+field,type=Path,default=val)
    args=parser.parse_args()
    (stage if args.action=="stage" else score)(args)


if __name__=="__main__":
    main()
