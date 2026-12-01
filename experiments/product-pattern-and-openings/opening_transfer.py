"""Run the locked opening filter on the eight preselected paired angled views."""

import argparse
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import torch

from opening_filter import (
    CAMERA_RUN, DATASET_ROOT, DEFAULT_OUT, PROTOCOL_PATH, candidate_ranks, depth_orders,
    digest, load_source_model, read, replay, serialize, subset, verify_replay, write,
)
from opening_score import pooled
from evaluation.calibrated_depth_pilot import BASELINE_SHA256, CAMERA_SHA256
from evaluation.calibrated_depth_support import CALIBRATION_SHA256
from evaluation.depth_prior_pilot import fixed_score
from evaluation.native_scale_panel import NONSEALED, check
from training.dataset import frame


def transfer_entries(transfer):
    snapshot_path = transfer / "panel.json"
    cache_path = transfer / "charts" / "receipt.json"
    panel, cache = read(snapshot_path), read(cache_path)
    panel_sha = digest(snapshot_path)
    cached = {row["id"]: row for row in cache["frames"]}
    entries = panel["frames"]
    if (not cache["complete"] or cache["snapshot_sha256"] != panel_sha or len(entries) != 8
            or len({row["family"] for row in entries}) != 8
            or {row["id"] for row in entries} != cached.keys()
            or any(row["split"] not in NONSEALED for row in entries)):
        raise ValueError("Expected complete chart receipt for the eight frozen nonsealed family pairs")
    return entries, cached, panel_sha, digest(cache_path)


@torch.inference_mode()
def stage(args):
    start = perf_counter()
    torch.set_num_threads(1)
    protocol = read(PROTOCOL_PATH)
    entries, cached, panel_sha, cache_sha = transfer_entries(args.transfer)
    for file, sha in (("baseline.pt", BASELINE_SHA256), ("camera.pt", CAMERA_SHA256),
                      ("calibrated-depth.json", CALIBRATION_SHA256)):
        check(args.camera_run / file, sha)
    frozen = load_source_model(args.camera_run)
    intrinsic = np.asarray(frozen[2]["intrinsic"])
    arms = (*protocol["controls"], *protocol["arms"])
    for arm in arms:
        (args.out / arm).mkdir(parents=True, exist_ok=False)
    rows = []
    for entry in entries:
        name = entry["id"]
        rgb = args.root / "frames" / name / "rgb.png"
        build, centers, confidence, valid, _, rotation, rays, _ = replay(
            rgb, entry["files"]["rgb.png"], cached[name], args.transfer / "charts", frozen)
        parent_folder = args.transfer / "builds"
        parent_sha, _ = verify_replay(parent_folder / "multiplier" / f"{name}.json", build)
        candidates = candidate_ranks(build, centers, confidence, valid)
        orders, evidence = depth_orders(candidates, centers, rotation, intrinsic, rays, protocol)
        hashes = {}
        for arm, order in orders.items():
            path = args.out / arm / f"{name}.json"
            path.write_bytes(serialize(subset(build, order, candidates.budget)))
            hashes[arm] = digest(path)
            if arm == "adjacency" and hashes[arm] != digest(parent_folder / arm / path.name):
                raise ValueError(f"Transfer adjacency control failed byte parity for {name}")
        rows.append(dict(id=name, outputs=candidates.budget, parent_sha256=parent_sha,
                         eligible=int(evidence["eligible"].sum()), arms=hashes))
    write(args.out / "source-receipt.json", dict(
        complete=True, frames=rows, arms=arms, panel_sha256=panel_sha, cache_sha256=cache_sha,
        protocol_sha256=digest(PROTOCOL_PATH), transfer_code_sha256=digest(Path(__file__)),
        filter_sha256=digest(Path(depth_orders.__code__.co_filename)), seconds=perf_counter() - start,
        device="cpu", torch=str(torch.__version__), command=[sys.executable, *sys.argv],
    ))


def score(args):
    start = perf_counter()
    entries, _, panel_sha, cache_sha = transfer_entries(args.transfer)
    source_path = args.out / "source-receipt.json"
    source = read(source_path)
    parent_scores_path = args.transfer / "scores.json"
    parent_scores = read(parent_scores_path)
    if (not source["complete"] or source["panel_sha256"] != panel_sha or source["cache_sha256"] != cache_sha
            or parent_scores["panel_sha256"] != panel_sha or parent_scores["cache_sha256"] != cache_sha
            or source["protocol_sha256"] != digest(PROTOCOL_PATH)):
        raise ValueError("Transfer scores and staged builds must use the same frozen cache and settings")
    for experiment in ("sky", "chart", "axis"):
        key = f"{experiment}_protocol_sha256"
        path = PROTOCOL_PATH.with_name(f"opening_{experiment}_protocol.json")
        if key in source and source[key] != digest(path):
            raise ValueError(f"Exploratory {experiment} settings changed after source staging")
    parent_rows = {row["id"]: row for row in parent_scores["frames"]}
    staged = {row["id"]: row for row in source["frames"]}
    if parent_rows.keys() != staged.keys() or staged.keys() != {row["id"] for row in entries}:
        raise ValueError("Transfer case sets differ")
    arms = ("parent", *source["arms"])
    rows = []
    for entry in entries:
        name = entry["id"]
        old, frozen = parent_rows[name], staged[name]
        parent_path = args.transfer / "builds" / "multiplier" / f"{name}.json"
        check(parent_path, frozen["parent_sha256"])
        parent = read(parent_path)
        parent_blocks = {tuple(block["xyz"]): block for block in parent["blocks"]}
        builds = dict(parent=parent)
        for arm in source["arms"]:
            path = args.out / arm / parent_path.name
            check(path, frozen["arms"][arm])
            build = read(path)
            if (len(build["blocks"]) != frozen["outputs"]
                    or any(parent_blocks.get(tuple(block["xyz"])) != block for block in build["blocks"])):
                raise ValueError(f"Transfer subset or budget changed for {arm}/{name}")
            builds[arm] = build
        _, owners, visible = frame(args.root, entry, entry["split"])
        truth = {tuple(block["xyz_world"]): block["block_id"] for block in visible.values()}
        shift = tuple(old["multiplier"]["registration"])
        metrics = {arm: dict(fixed_score(entry, build, owners, visible, truth, shift), outputs=len(build["blocks"]))
                   for arm, build in builds.items()}
        for control, previous in (("parent", old["multiplier"]), ("adjacency", old["adjacency"])):
            if any(metrics[control][key] != previous[key] for key in ("correct", "correct_id", "own", "own_id", "extras")):
                raise ValueError(f"Previous transfer score failed parity for {control}/{name}")
        rows.append(dict(id=name, paired_frontal_id=entry["paired_frontal_id"], family=entry["family"], scores=metrics))
    totals = pooled(rows, arms)
    write(args.out / "scores.json", dict(
        frames=rows, totals=totals, source_receipt_sha256=digest(source_path),
        parent_scores_sha256=digest(parent_scores_path), seconds=perf_counter() - start,
        command=[sys.executable, *sys.argv],
    ))
    print(totals, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("stage", "score"))
    parser.add_argument("--root", type=Path, default=DATASET_ROOT)
    parser.add_argument("--camera-run", type=Path, default=CAMERA_RUN)
    parser.add_argument("--transfer", type=Path, default=DEFAULT_OUT.parent / "transfer")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT / "transfer")
    args = parser.parse_args()
    (stage if args.step == "stage" else score)(args)


if __name__ == "__main__":
    main()
