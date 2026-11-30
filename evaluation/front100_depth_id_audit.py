"""Trace exact-owner ID changes in hash-matched Front 100 equal-output replay."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
import torch

from evaluation import front100_pretrained_transfer as transfer
from evaluation.front100_image_depth_transfer import read_features, stage
from evaluation.image_depth_calibration import GLOBAL, RIDGE, load_frozen
from evaluation.training_report import trace
from training.dataset import digest


MODES = ("equal_output", "equal_output_affine_shift")
ARMS = (GLOBAL, RIDGE)
TRANSFER_SHA256 = "f8203b7ad0135bdb75e382cfc6caac72a2d539eac630c513dad03a306847185c"


def exact_owners(traced, truth):
    return {point for point, (own, name) in traced.items() if own and name == truth.get(point)}


def changed(points, alternative, truth):
    rows = []
    for point in sorted(points):
        other = alternative.get(point)
        if other is None:
            reason = "coordinate_absent"
        else:
            reason = "correct_owner_wrong_id" if other[0] else "different_owner_evidence"
        rows.append(dict(xyz=point, truth_id=truth[point], reason_in_other_arm=reason,
                         other_winning_id=other[1] if other is not None else None))
    return rows


@torch.inference_mode()
def run(args):
    torch.set_num_threads(1)
    transfer.check_hash(args.transfer, TRANSFER_SHA256)
    previous = transfer.read(args.transfer)
    hashes = previous["artifacts_sha256"]
    for path, key in ((args.snapshot, "snapshot"), (args.checkpoint, "checkpoint"),
                      (args.fitting_receipt, "fitting_receipt"), (args.pose_receipt, "historical_pose"),
                      (args.archived_cache / "receipt.json", "archived_cache"),
                      (args.encoder_cache / "receipt.json", "encoder_cache")):
        transfer.check_hash(path, hashes[key])
    frame_receipts = transfer.unique_rows(previous["frames"])
    saved_scores = {(arm, mode): transfer.unique_rows(previous["arms"][arm]["builds"][mode]["frames"])
                    for arm in ARMS for mode in MODES}
    fixture = args.fixture_root / "frames" / transfer.DATASET
    entries, release = transfer.read_snapshot(fixture, args.snapshot)
    selected = [entry for entry in entries if any(scores[entry["id"]]["own_id"] for scores in saved_scores.values())]
    fields = transfer.unique_rows(transfer.read(args.archived_cache / "receipt.json")["frames"])
    history = transfer.unique_rows(transfer.read(args.pose_receipt)["frames"])
    tokens, _ = read_features(args, entries, transfer.read(args.fitting_receipt))
    model, reader, saved, rays, calibration, _, _ = load_frozen(args.camera_run)
    frozen = model, reader, saved, rays, calibration
    fit = transfer.read(args.checkpoint)["fit"]
    staged = [stage(entry, fixture, args, fields, tokens, history, frozen, fit) for entry in selected]
    intrinsic = np.asarray(saved["intrinsic"])
    details = {mode: [] for mode in MODES}
    for case in staged:
        entry = case["entry"]
        name = entry["id"]
        receipt = case["receipt"]
        expected = frame_receipts[name]
        if any(receipt[key] != expected[key] for key in ("build_sha256", "equal_output_count", "applied_offsets_blocks")):
            raise ValueError(f"Frozen source outputs or output budget changed on {name}")
        owners, visible, truth, _, _ = transfer.load_reference(fixture / name, entry, release[name], intrinsic)
        for mode, frame_rows in details.items():
            traced, exact = {}, {}
            for arm in ARMS:
                score = saved_scores[arm, mode][name]
                traced[arm] = trace(case["limited"][arm], owners, visible, score["registration"])
                exact[arm] = exact_owners(traced[arm], truth)
                if len(exact[arm]) != score["own_id"]:
                    raise ValueError(f"Exact owner ID total disagrees with finished transfer: {name}, {arm}, {mode}")
            retained = exact[GLOBAL] & exact[RIDGE]
            frame_rows.append(dict(id=name, family=entry["family"], retained_xyz=sorted(retained),
                                   lost=changed(exact[GLOBAL] - exact[RIDGE], traced[RIDGE], truth),
                                   gained=changed(exact[RIDGE] - exact[GLOBAL], traced[GLOBAL], truth)))
    result = {}
    for mode, frames in details.items():
        losses = Counter(row["reason_in_other_arm"] for frame in frames for row in frame["lost"])
        gains = Counter(row["reason_in_other_arm"] for frame in frames for row in frame["gained"])
        retained = sum(len(frame["retained_xyz"]) for frame in frames)
        if (retained + losses.total(), retained + gains.total()) != tuple(
                previous["arms"][arm]["builds"][mode]["own_id"] for arm in ARMS):
            raise ValueError("Audited owner changes do not reconcile with the full transfer")
        result[mode] = dict(retained=retained, losses=dict(losses), gains=dict(gains), frames=frames)
    out = dict(transfer_scores_sha256=TRANSFER_SHA256, code_sha256=digest(Path(__file__)),
               selected_frames=len(staged), full_panel_frames=len(entries), modes=result)
    with args.out.open("x", encoding="utf8") as handle:
        json.dump(out, handle, indent=2, allow_nan=False)
        handle.write("\n")
    print(json.dumps({mode: {key: value for key, value in stats.items() if key != "frames"}
                      for mode, stats in result.items()}, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("transfer", "fixture-root", "snapshot", "fitting-receipt", "checkpoint", "camera-run",
                 "archived-cache", "encoder-cache", "pose-receipt", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Use a fresh audit output path")
    run(args)


if __name__ == "__main__":
    main()
