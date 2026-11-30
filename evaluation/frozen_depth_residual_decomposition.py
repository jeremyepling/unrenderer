"""Separate a fitted depth residual's per-image median and spatial variation without fitting."""

import argparse
from functools import partial
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn

from evaluation.calibrated_depth_pilot import BASELINE_SHA256, CAMERA_SHA256, V1_MODEL_SHA256, check_hash
from evaluation.calibrated_depth_support import (
    CALIBRATION_SHA256, read_development_depth, read_frozen_calibration,
)
from evaluation.camera_relative_pilot import DEVELOPMENT_SHA256, TRAIN_SHA256, cohort, common_checkpoint_settings
from evaluation.depth_prior_pilot import read, secondary_depth, secondary_receipts
from evaluation.frozen_depth_feature_probe import (
    HIDDEN_WIDTH, PCA_WIDTH, REPRESENTATIONS, evaluate, feature_receipt, prepare, sampling_grid,
)
from evaluation.secondary_depth_check import SECONDARY_SHA256
from training.dataset import digest
from unrenderer.camera_relative import load_reader, patch_rays
from unrenderer.native import NativeReader


FULL = REPRESENTATIONS[1]
MEDIAN = "v2_foreground_median_residual"
SPATIAL = "v2_zero_median_spatial_residual"


def residual_component(features, head, mode, medians):
    residual = head(features)
    median = torch.quantile(residual, 0.5)
    if mode == MEDIAN:
        medians.append(float(median))
        return median.expand_as(residual)
    return residual - median


def run(args):
    start = perf_counter()
    torch.set_num_threads(1)
    original = args.probe_run / "scores.json"
    archive = read(original)
    artifact = archive["artifact_sha256"]
    expected = dict(train=TRAIN_SHA256, baseline=BASELINE_SHA256, challenger=CAMERA_SHA256,
                    calibration=CALIBRATION_SHA256, depth_encoder=V1_MODEL_SHA256,
                    primary=DEVELOPMENT_SHA256, secondary=SECONDARY_SHA256)
    if any(artifact.get(key) != sha for key, sha in expected.items()):
        raise ValueError("Use the existing V2 head trained on the frozen affine depth probe")
    for role in ("primary", "secondary"):
        check_hash(getattr(args, role), expected[role])
    path = args.probe_run / "heads.pt"
    head_sha = check_hash(path, artifact["head_checkpoint"])
    state = torch.load(path, map_location="cpu", weights_only=True)
    head = nn.Sequential(nn.Linear(10 + PCA_WIDTH, HIDDEN_WIDTH), nn.ReLU(), nn.Linear(HIDDEN_WIDTH, 1))
    head.load_state_dict(state["heads"][FULL])
    head.eval()
    prior = args.camera_run
    baseline_path, camera_path = prior / "baseline.pt", prior / "camera.pt"
    check_hash(baseline_path, BASELINE_SHA256)
    check_hash(camera_path, CAMERA_SHA256)
    fit, primary_archive, primary_fields = read_frozen_calibration(prior / "calibrated-depth.json")
    baseline = torch.load(baseline_path, map_location="cpu", weights_only=True)
    camera, saved = load_reader(camera_path)
    common_checkpoint_settings(baseline, saved, TRAIN_SHA256)
    model = NativeReader(len(saved["materials"])).eval()
    model.load_state_dict(baseline["weights"])
    rays = patch_rays(saved["size"], np.asarray(saved["intrinsic"]))
    grid = sampling_grid(saved["size"])
    primary, secondary = map(cohort, (args.primary, args.secondary))
    secondary_cache = prior / "source-depth-secondary"
    secondary_archive, secondary_fields = secondary_receipts(
        secondary_cache, prior / "secondary-depth.json", secondary)
    args.out.mkdir(parents=True, exist_ok=False)

    def compare(role, entries, split, read_depth, frozen_scores):
        feature_rows, feature_sha = feature_receipt(args.features / role, entries, expected[role])
        if feature_sha != artifact["feature_receipts"][role]:
            raise ValueError(f"The source feature cache changed for {role}")
        medians = []

        def source(entry):
            rgb, fields, affine, inputs = prepare(
                args, entry, role, read_depth, feature_rows, model, camera, saved, rays, grid,
                fit, state["projections"])
            return rgb, fields, affine, {name: inputs[FULL] for name in (FULL, MEDIAN, SPATIAL)}

        heads = {FULL: head, MEDIAN: partial(residual_component, head=head, mode=MEDIAN, medians=medians),
                 SPATIAL: partial(residual_component, head=head, mode=SPATIAL, medians=medians)}
        result = evaluate(args, entries, split, source, frozen_scores, saved, heads)
        earlier = {row["id"]: row["build_sha256"][FULL] for row in archive[role]["frames"]}
        if any(row["build_sha256"][FULL] != earlier[row["id"]] for row in result["frames"]):
            raise ValueError(f"The original fitted V2 builds changed on {role}")
        result["foreground_residual_median_blocks"] = {
            entry["id"]: median for entry, median in zip(entries, medians, strict=True)}
        return result

    result = dict(
        original_probe_sha256=digest(original), head_checkpoint_sha256=head_sha,
        code_sha256={"decomposition": digest(Path(__file__)),
                     "evaluation": digest(Path(evaluate.__wrapped__.__code__.co_filename))},
        method="Add the per-image median residual over valid predicted foreground or the residual after "
               "subtracting that median to the same frozen affine depth. Apply the original positive "
               "depth clamp after the addition. Neither arm uses labels during prediction.",
        optimization_updates=0,
        primary=compare("primary", primary, "train", lambda rgb, entry: read_development_depth(
            prior / "v1-full", entry, rgb, primary_fields[entry["id"]]), primary_archive),
        secondary=compare("secondary", secondary, "validation", lambda rgb, entry: secondary_depth(
            secondary_cache, entry, rgb, secondary_fields[entry["id"]]), secondary_archive),
        elapsed_seconds=perf_counter() - start,
    )
    with (args.out / "scores.json").open("x", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2, allow_nan=False)
        handle.write("\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "primary", "secondary", "features", "camera-run", "probe-run", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    run(args)


if __name__ == "__main__":
    main()
