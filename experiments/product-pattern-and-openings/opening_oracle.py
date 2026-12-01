"""Bound avoidable blockers on the three frozen landmarks using scoring-side answers."""

import argparse
from itertools import product
from pathlib import Path
import sys

import numpy as np

from opening_filter import (
    DATASET_ROOT, DEFAULT_OUT, MULTIPLIER, PREVIOUS_RUN, digest, read, serialize, subset, write,
)
from opening_score import LANDMARKS, coordinates, fixed_score, inspect_cells, inspect_landmarks
from training.dataset import frame


def blocked_counts(points, camera, xs, ys, limits):
    """Measure each cube's obstruction of the fixed landmark rays in forward depth."""
    intrinsic = np.asarray(camera["K"])
    rotation = np.asarray(camera["world_to_camera_rotation"])
    eye = np.asarray(camera["eye_world"])
    xx, yy = np.meshgrid((xs + .5 - intrinsic[0, 2]) / intrinsic[0, 0],
                         (ys + .5 - intrinsic[1, 2]) / intrinsic[1, 1])
    rays = np.stack((xx, yy, np.ones_like(xx)), axis=-1).reshape(-1, 3) @ rotation
    inverse = 1 / np.where(np.abs(rays) > 1e-14, rays, 1e-14)
    counts = np.zeros(len(points), dtype=np.int64)
    for index, point in enumerate(points):
        relative = point - eye
        a, b = relative * inverse, (relative + 1) * inverse
        enter = np.maximum(.05, np.minimum(a, b).max(-1))
        exit_ = np.maximum(a, b).min(-1)
        counts[index] = ((enter <= exit_) & (enter < limits.ravel())).sum()
    return counts


def oracle_order(parent, shift, truth, camera, owners, depth, landmarks, adjacency):
    xyz = np.asarray([block["xyz"] for block in parent["blocks"]])
    world = xyz + shift
    exact = np.asarray([tuple(point) in truth for point in world])
    world_air = set()
    for box in landmarks["opening_cells"].values():
        world_air.update(product(*(range(start, stop + 1) for start, stop in zip(box[:3], box[3:]))))
    audited_air = np.asarray([tuple(point) in world_air for point in world])
    blocked_rays = np.zeros(len(world), dtype=np.int64)
    for box in landmarks["openings"].values():
        left, top, right, bottom = (value * 2 for value in box)
        xs, ys = np.arange(left + 2, right, 4), np.arange(top + 2, bottom, 4)
        pixels = np.ix_(ys, xs)
        limit = np.where(owners[pixels] > 0, depth[pixels] - .5, np.inf)
        blocked_rays += blocked_counts(world, camera, xs, ys, limit)
    blocker = audited_air | (blocked_rays > 0)
    if (blocker & exact).any():
        raise ValueError("Visible reference blocks must agree with audited world-air and source sightlines")
    material_score = np.asarray([block["material_score"] for block in parent["blocks"]])
    x, y, z = xyz.T
    order = np.lexsort((z, y, x, -material_score, -adjacency, blocked_rays, blocker, ~exact))
    return order, exact, blocker


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DATASET_ROOT)
    parser.add_argument("--prior", type=Path, default=PREVIOUS_RUN)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    source_path = args.out / "source-receipt.json"
    source = read(source_path)
    if not source["complete"] or digest(LANDMARKS) != source["protocol"]["prior_landmarks_sha256"]:
        raise ValueError("Run source staging first and use the exact prior landmark masks")
    source_rows = {row["id"]: row for row in source["frames"]}
    parent_rows = {row["id"]: row for row in read(args.prior / "scores.json")["frames"]}
    panel = {row["id"]: row for row in read(args.prior / "panel.json")["frames"]}
    target = args.out / "oracle_opening"
    target.mkdir(exist_ok=True)
    result = {}
    for name, landmarks in read(LANDMARKS).items():
        row = source_rows[name]
        entry = parent_rows[name]
        shift = tuple(entry["scores"]["ordinary"][MULTIPLIER]["registration"])
        parent_path = args.prior / "builds" / MULTIPLIER / f"{name}.json"
        if digest(parent_path) != row["parent_sha256"]:
            raise ValueError(f"Frozen parent changed for {name}")
        parent = read(parent_path)
        rgb, owners, visible = frame(args.root, entry, entry["split"])
        labels, native, world_path = (rgb.with_name(file) for file in (
            "labels.json", "labels.npz", "world-readback.json"))
        if any(digest(path) != panel[name]["files"][path.name] for path in (labels, native, world_path)):
            raise ValueError(f"Landmark reference changed for {name}")
        camera = read(labels)["camera"]
        truth = {tuple(block["xyz_world"]): block["block_id"] for block in visible.values()}
        world = {tuple(block[axis] for axis in "xyz") for block in read(world_path)}
        evidence_path = args.out / "evidence" / f"{name}.npz"
        if digest(evidence_path) != row["evidence_sha256"]:
            raise ValueError(f"Frozen candidate rankings changed for {name}")
        with np.load(native, allow_pickle=False) as native_data, np.load(evidence_path, allow_pickle=False) as evidence:
            depth = native_data["depth_z"]
            order, exact, blockers = oracle_order(parent, shift, truth, camera, owners, depth, landmarks, evidence["adjacency"])
        budget = row["budget"]
        if int(exact.sum()) > budget:
            raise ValueError(f"Budget cannot preserve all exact parent positions for {name}")
        build = subset(parent, order, budget)
        path = target / f"{name}.json"
        path.write_bytes(serialize(build))
        model = coordinates(build, shift)
        rays = inspect_landmarks(landmarks, owners, depth, visible, camera, dict(oracle=model))
        retained_blockers = int(blockers[order[:budget]].sum())
        if retained_blockers == 0 and any(r["kind"] == "opening" and r["blocked"]["oracle"] for r in rays.values()):
            raise ValueError(f"Per-block obstruction disagrees with the aggregate ray audit for {name}")
        result[name] = dict(parent_candidates=len(parent["blocks"]), output_budget=budget,
                            parent_blockers=int(blockers.sum()), oracle_blockers=retained_blockers,
                            scores=fixed_score(entry, build, owners, visible, truth, shift),
                            cells=inspect_cells(landmarks, world, truth, dict(oracle=model)),
                            screenshot_windows=rays, build_sha256=digest(path))
    write(target / "scores.json", dict(
        method="Landmark-only label oracle. Preserve exact parent positions first. Exclude audited world-air cells "
               "and candidates that occlude a frozen landmark ray before using other extras to fill the budget.",
        source_receipt_sha256=digest(source_path), landmarks_sha256=digest(LANDMARKS),
        code_sha256=digest(Path(__file__)), command=[sys.executable, *sys.argv], cases=result,
    ))


if __name__ == "__main__":
    main()
