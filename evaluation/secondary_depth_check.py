"""Replay frozen RGB depth variants on a disjoint secondary development cohort."""
import argparse
import json
from pathlib import Path

import torch

from evaluation.calibrated_depth_pilot import (
    BASELINE_SHA256, CAMERA_SHA256, V1_MODEL_SHA256, check_hash, invert, load_depth,
    predicted_fields, score_build, substitute_depth,
)
from evaluation.camera_relative_pilot import ATLAS_RECEIPT, cohort, measure
from evaluation.material_atlas_probe import Atlas, load_atlas
from evaluation.material_atlas_swap import predict_materials
from evaluation.position_support import builds_from_votes
from evaluation.training_report import summarize
from training.dataset import digest, frame
from unrenderer.camera_relative import build_from_centers, load_reader, patch_rays, world_centers
from unrenderer.native import NativeReader, native_rgb
import numpy as np


SECONDARY_SHA256 = "e413583f535ea2d907784b5e52d40a354c2876486d2cfc51e8f57fc3439e459d"


@torch.inference_mode()
def analyze(args):
    torch.set_num_threads(1)
    check_hash(args.secondary, SECONDARY_SHA256)
    check_hash(args.baseline, BASELINE_SHA256)
    check_hash(args.challenger, CAMERA_SHA256)
    training = cohort(args.train)
    primary = cohort(args.primary)
    entries = cohort(args.secondary)
    if {e["family"] for e in entries} & {e["family"] for e in training + primary}:
        raise ValueError("Secondary cohort overlaps the fitting or first development families")
    calibration = json.loads(args.calibration.read_text())
    hashes = calibration["artifact_sha256"]
    for key, path in (("train", args.train), ("development", args.primary),
                      ("baseline", args.baseline), ("challenger", args.challenger)):
        check_hash(path, hashes[key])
    frozen = json.loads((args.cache/"receipt.json").read_text())
    if (frozen["snapshot_sha256"], frozen["model_sha256"]) != (SECONDARY_SHA256, V1_MODEL_SHA256):
        raise ValueError("Unexpected cached depth input")
    cached = {row["id"]: row for row in frozen["frames"]}
    weights = torch.load(args.baseline, map_location="cpu", weights_only=True)
    baseline = NativeReader(len(weights["materials"])).eval()
    baseline.load_state_dict(weights["weights"])
    camera, weights_camera = load_reader(args.challenger)
    intrinsic = np.asarray(weights_camera["intrinsic"])
    rays = patch_rays(weights_camera["size"], intrinsic)
    rows = {}
    atlas_rows = []
    atlas = None
    if args.atlas:
        loaded = load_atlas(args.atlas, frozenset(weights["materials"]))
        if loaded.receipt != ATLAS_RECEIPT:
            raise ValueError("Unexpected atlas revision")
        atlas = Atlas(loaded.descriptors, loaded.templates,
                      {"atlas_closed": loaded.catalogs["atlas_closed"]}, loaded.receipt)
    for entry in entries:
        name = entry["id"]
        rgb = args.root/"frames"/name/"rgb.png"
        check_hash(rgb, cached[name]["rgb_sha256"])
        raw = load_depth(args.cache/(name+".npz"), cached[name]["depth_sha256"])
        ids, confidence, votes, depth, valid, ray, rotation = predicted_fields(
            rgb, baseline, camera, weights_camera, rays)
        variants, _ = substitute_depth(raw, depth, valid, calibration["fit"])
        logits, xyz, _ = baseline(native_rgb(rgb)[None])
        builds = {"regression": builds_from_votes(
            logits[0], xyz[0], weights["materials"], weights["size"])["independent"]}
        for name, value in variants.items():
            if name == "constant_learned_median":
                continue
            centers = (world_centers(votes, intrinsic, rotation) if name == "learned_depth"
                       else invert(ray, value, rotation))
            builds[name] = build_from_centers(centers, ids, confidence, weights["materials"])
        global_build = builds["v1_global_affine"]
        if atlas:
            materials = predict_materials(rgb, atlas, {"global": global_build})
        _, owners, visible = frame(args.root, entry, "validation")
        for name, build in builds.items():
            rows.setdefault(name, []).append(score_build(entry, build, owners, visible))
        if atlas:
            _, comparison = measure(entry, global_build, materials, owners, visible,
                                    atlas.support["atlas_closed"])
            atlas_rows.append(comparison["atlas_closed"])
    return dict(scope="RGB pose and frozen calibration, shared learned material, new views",
                secondary_sha256=digest(args.secondary), calibration_sha256=digest(args.calibration),
                cache_sha256=digest(args.cache/"receipt.json"),
                arms={name: dict(**summarize(rs), frames=rs) for name, rs in rows.items()},
                atlas_global=(dict(**summarize(atlas_rows), frames=atlas_rows,
                                   atlas=atlas.receipt) if atlas else None))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "train", "primary", "secondary", "baseline", "challenger", "calibration", "cache", "out"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--atlas", type=Path)
    args = parser.parse_args()
    result = analyze(args)
    with args.out.open("x", encoding="utf-8") as file:
        json.dump(result, file, indent=2, allow_nan=False)
        file.write("\n")
