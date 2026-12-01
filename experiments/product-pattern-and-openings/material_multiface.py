"""Recover material evidence from additional photographed faces voting for one block."""
import argparse
from collections import Counter, defaultdict
from contextlib import nullcontext
import gzip
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
from PIL import Image
import torch

from material_rank import LOCAL, PatternAtlas
from material_track import sample_chart_cells
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "product-neighbor-filter"))
from neighbor_filter import (CAMERA_RUN, DATASET_ROOT, MULTIPLIER, PREVIOUS_RUN,
                             load_source_model, patch_candidates, replay, visible_normals)
from evaluation.training_report import trace
from training.dataset import digest, frame


WORKSPACE = Path(__file__).resolve().parents[4]
ATLAS = WORKSPACE/"workspace/artifacts/reconstruction-fixtures/floating-front-100-v1-java26.3/atlas"
OUT = WORKSPACE/"unrenderer/runs/product-pattern-and-openings-36"
BASE = WORKSPACE/"unrenderer/runs/product-neighbor-filter-36/adjacency"
ARMS = ("fixed_pattern_legacy", "source_face_expansion", "source_face_consensus")
MIN_NORMAL_COSINE = .86
MAX_FACES = 3
MIN_SUPPORT = 5


def read(path):
    return json.loads(path.read_bytes())


def signed_face_mask(normals, rotation, rays):
    axes, signs, strength = visible_normals(normals, rotation, rays)
    return axes * 2 + (signs > 0).astype(int), strength >= MIN_NORMAL_COSINE


def candidate_faces(votes, signs, reliable, original_indices, roster):
    """Choose a central native patch for each supported signed cube face."""
    views = defaultdict(list)
    for y,x in np.argwhere((votes >= 0) & reliable):
        views[int(votes[y,x])].append((int(y),int(x),int(signs[y,x])))
    virtual = []
    keys = []
    for index, block in enumerate(roster):
        witnesses = np.asarray(views[original_indices[tuple(block["xyz"])]], dtype=int)
        modes = []
        for face in range(6):
            if not len(witnesses):
                break
            hits = witnesses[witnesses[:,2]==face,:2]
            if len(hits) < MIN_SUPPORT:
                continue
            center = np.median(hits,axis=0)
            y,x = hits[np.argmin(abs(hits-center).sum(1))].tolist()
            if [x,y] != block["evidence_xy"]:
                modes.append((len(hits),face,x,y))
        for support, face, x,y in sorted(modes,key=lambda row:(-row[0],row[1]))[:MAX_FACES]:
            virtual.append(dict(evidence_xy=[x,y]))
            keys.append((index,face,support))
    return virtual, keys


@torch.inference_mode()
def stage(args):
    start = perf_counter()
    torch.set_num_threads(1)
    frozen = load_source_model(args.camera_run)
    atlas = PatternAtlas(args.atlas, set(frozen[2]["materials"]))
    panel_path = args.prior/"panel.json"
    panel = read(panel_path)
    cache = args.prior/"charts"
    cached = {row["id"]:row for row in read(cache/"receipt.json")["frames"]}
    material_path = args.material/"source-receipt.json"
    material = read(material_path)
    if material["label_access"] or material["panel_sha256"]!=digest(panel_path):
        raise ValueError("Material choices must come from the exact source panel")
    material_by_id = {row["id"]:row for row in material["frames"]}
    chooser_path = args.chooser / "source-receipt.json" if args.chooser else None
    chooser_rows = {}
    if chooser_path:
        chooser = read(chooser_path)
        if chooser["label_access"] or not chooser["complete"] or chooser["candidate_source_sha256"] != digest(material_path):
            raise ValueError("The frozen chooser must match this exact source candidate receipt")
        chooser_rows = {row["id"]: row for row in chooser["frames"]}
    args.out.mkdir(parents=True,exist_ok=False)
    frames=[]
    for entry in panel["frames"]:
        name=entry["id"]
        image=args.root/"frames"/name/"rgb.png"
        parent,centers,confidence,valid,normals,rotation,rays,_=replay(image,entry["files"]["rgb.png"],cached[name],cache,frozen)
        parent_xyz=np.asarray([row["xyz"] for row in parent["blocks"]])
        original={tuple(xyz):i for i,xyz in enumerate(parent_xyz)}
        votes,_=patch_candidates(centers,confidence,valid,parent_xyz)
        signs,reliable=signed_face_mask(normals,rotation,rays)
        source=args.material/"source"/(name+".json.gz")
        fixed=args.fixed/(name+".json")
        ref=material_by_id[name]
        if (digest(source),digest(fixed))!=(ref["source_rankings_sha256"],ref["adjacency_build_sha256"]):
            raise ValueError("Mismatched fixed material and cleanup artifacts")
        roster=read(fixed)["blocks"]
        virtual,meta=candidate_faces(votes,signs,reliable,original,roster)
        chart=cache/name/"charts.json"
        packet=read(chart)
        surface_path=chart.parent/"source-handoff"/"surfaces.json"
        if digest(surface_path)!=packet["surfaces_sha256"]:
            raise ValueError("Source surfaces changed")
        surfaces={plane["id"]:plane["support"] for plane in read(surface_path)["planes"]}
        with Image.open(image) as screenshot:
            rgb=np.asarray(screenshot.convert("RGB"),dtype=np.float32)/255
        grouped=defaultdict(dict)
        best_by_cell={}
        if virtual:
            chart_ids,cropped=sample_chart_cells(packet,surfaces,rgb,virtual,normals)
            for i,key in enumerate(chart_ids):
                if key is None:
                    continue
                block,face,support=meta[i]
                if key not in best_by_cell:
                    xy,mask,*_=cropped[key]
                    def rank(part):
                        xs,ys=xy[part].T
                        samples=rgb[ys,xs]
                        return atlas.ranks(samples,samples,part)["matches"]["closed"]["pattern_then_chroma"]["top"][0]
                    whole,local=rank(mask),rank(mask&LOCAL)
                    best_by_cell[key]=(whole,local)
                guess,local=best_by_cell[key]
                if guess==local and (key not in grouped[block] or grouped[block][key][0]<support):
                    grouped[block][key] = (support,face,guess,virtual[i]["evidence_xy"])
        seen=Counter()
        output=args.out/(name+".json.gz")
        predictions = args.chooser / (name + ".json.gz") if chooser_path else None
        if predictions and digest(predictions) != chooser_rows[name]["predictions_sha256"]:
            raise ValueError(f"Frozen chooser product changed on {name}")
        context = gzip.open(predictions, "rt", encoding="utf-8") if predictions else nullcontext()
        with (gzip.open(source, "rt", encoding="utf-8") as ranked,
              gzip.open(output, "wt", encoding="utf-8") as target, context as choices):
            choice_stream = choices if choices else [None] * len(roster)
            for i,(line, choice) in enumerate(zip(ranked, choice_stream, strict=True)):
                row=json.loads(line)
                if row["xyz"]!=roster[i]["xyz"] or row["evidence_xy"]!=roster[i]["evidence_xy"]:
                    raise ValueError("Candidate order disagrees")
                c=row.get("chart")
                baseline=c["full"]["matches"]["closed"]["pattern_then_chroma"]["top"][0] if c else row["legacy"]["rgb_closed"][0]
                alt=sorted(grouped[i].values(),key=lambda a:(-a[0],a[1],a[2],a[3]))
                expanded=alt[0][2] if not c and alt else baseline
                distinct=defaultdict(set)
                for _,face,label,_ in alt:
                    distinct[label].add(face//2)
                agree=[name for name,axes in distinct.items() if len(axes)>=2]
                cons=agree[0] if len(agree)==1 else expanded
                seen["covered_alternate"]+=bool(alt)
                seen["changed_expansion"]+=baseline!=expanded
                seen["changed_consensus"]+=expanded!=cons
                rankings = dict(zip(ARMS, (baseline, expanded, cons), strict=True))
                alternative = alt[0] if not c and alt else None
                if choice is not None:
                    picked = json.loads(choice)
                    if picked["xyz"] != row["xyz"] or picked["evidence_xy"] != row["evidence_xy"]:
                        raise ValueError("Frozen chooser and face evidence differ")
                    if c:
                        keep = picked["chart"]["logistic"]
                        rankings.update(chooser_legacy=keep, chooser_learned=keep,
                                        chooser_faces_legacy=keep, chooser_faces_learned=keep)
                    else:
                        legacy, learned = picked["legacy"], picked["learned"]
                        rankings.update(chooser_legacy=legacy, chooser_learned=learned,
                                        chooser_faces_legacy=alternative[2] if alternative else legacy,
                                        chooser_faces_learned=alternative[2] if alternative else learned)
                target.write(json.dumps(dict(xyz=row["xyz"], evidence_xy=row["evidence_xy"], chart=bool(c),
                    alternative_evidence=alternative[3] if alternative else None, rankings=rankings),
                    separators=(",", ":"))+"\n")
        frames.append(dict(id=name,output_sha256=digest(output),parent_sha256=digest(fixed),counts=seen))
        print(name,dict(seen),flush=True)
    result=dict(complete=True,panel_sha256=digest(panel_path),stage_seconds=perf_counter()-start,
                material_receipt_sha256=digest(material_path), code_sha256=digest(Path(__file__)), frames=frames,
                chooser_receipt_sha256=digest(chooser_path) if chooser_path else None,
                policy="At most three signed face representatives per candidate. Add a new chart crop only on "
                       "whole/local material agreement. Replace an older ID only when two distinct face axes agree.")
    (args.out/"source.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")


def score(args):
    source_path=args.out/"source.json"
    staged=read(source_path)
    panel_path=args.prior/"panel.json"
    if not staged["complete"] or staged["panel_sha256"]!=digest(panel_path):
        raise ValueError("Source receipt must match evaluation")
    source={r["id"]:r for r in staged["frames"]}
    before={r["id"]:r for r in read(args.prior/"scores.json")["frames"]}
    rows=[]
    for capture in read(panel_path)["frames"]:
        name=capture["id"]
        src=args.out/(name+".json.gz")
        build=args.fixed/(name+".json")
        if (digest(src),digest(build))!=(source[name]["output_sha256"],source[name]["parent_sha256"]):
            raise ValueError("Frozen face rankings changed")
        old=before[name]
        shift=(old["scores"]["ordinary"][MULTIPLIER] if "scores" in old else old["multiplier"])["registration"]
        _,owners,visible=frame(args.root,capture,capture["split"])
        truth={tuple(b["xyz_world"]):b["block_id"] for b in visible.values()}
        fixed = read(build)
        owned=trace(fixed,owners,visible,shift)
        owner_sampling = np.asarray(Image.fromarray(owners.astype(np.int32)).resize(
            tuple(fixed["evidence_size"]), Image.Resampling.NEAREST))
        counts=Counter()
        with gzip.open(src,"rt",encoding="utf-8") as stream:
            for line in stream:
                vote=json.loads(line)
                p=tuple(x+y for x,y in zip(vote["xyz"],shift,strict=True))
                if p not in truth:
                    continue
                is_owner=owned[p][0]
                counts["positions"]+=1
                counts["owned"]+=is_owner
                alternate = vote.get("alternative_evidence")
                if alternate:
                    counts["alternate_on_exact_coordinate"] += 1
                    x, y = alternate
                    seen = visible.get(int(owner_sampling[y, x]))
                    if seen and tuple(seen["xyz_world"]) == p:
                        counts["alternate_on_same_photographed_block"] += 1
                        counts["alternate_named_right"] += vote["rankings"]["source_face_expansion"] == truth[p]
                for arm,guess in vote["rankings"].items():
                    counts[arm+"/exact"]+=guess==truth[p]
                    counts[arm+"/own_id"]+=is_owner and guess==truth[p]
        rows.append(dict(id=name,fit_seen=old.get("fit_family_overlap",False),counts=counts))
    summary={group:sum((row["counts"] for row in selected),Counter()) for group,selected in (
        ("all",rows),("fit_disjoint",[r for r in rows if not r["fit_seen"]]))}
    result=dict(source_sha256=digest(source_path),rows=rows,summary=summary)
    (args.out/"scores.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(summary,indent=2),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("stage","score"))
    for name,default in (("root",DATASET_ROOT),("prior",PREVIOUS_RUN),("fixed",BASE),
                         ("camera-run",CAMERA_RUN),("material",OUT/"material"),("atlas",ATLAS),("out",OUT/"multiface")):
        parser.add_argument("--"+name,default=default,type=Path)
    parser.add_argument("--chooser", type=Path, help="Optional frozen material choices on the same chart crops")
    args=parser.parse_args()
    (stage if args.action=="stage" else score)(args)


if __name__=="__main__":
    main()
