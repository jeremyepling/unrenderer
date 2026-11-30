"""Fit and replay a small source-only image offset over the frozen affine depth field."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image
import torch
from torch import nn
import torch.nn.functional as F

from evaluation.calibrated_depth_pilot import (
    BASELINE_SHA256, CAMERA_SHA256, TRAIN_CACHE_SHA256, V1_MODEL_SHA256, check_hash, load_training_cache,
    predicted_fields, read_camera, substitute_depth,
)
from evaluation.calibrated_depth_support import CALIBRATION_SHA256, read_development_depth, read_frozen_calibration
from evaluation.camera_relative_pilot import DEVELOPMENT_SHA256, TRAIN_SHA256, cohort, common_checkpoint_settings
from evaluation.depth_prior_pilot import read, secondary_depth, secondary_receipts
from evaluation.frozen_depth_feature_probe import evaluate, feature_map, feature_receipt
from evaluation.frozen_depth_residual_decomposition import MEDIAN
from evaluation.material_swap import fingerprint
from evaluation.pretrained_depth_global_shift import (
    BIAS_QUANTILES, GLOBAL, SOURCE, decode, fit_shift, shift_feature, shifted_field, target_correction,
)
from evaluation.secondary_depth_check import SECONDARY_SHA256
from training.camera_relative import SAMPLE_INDEX
from training.dataset import digest, frame
from unrenderer.camera_relative import PATCH_SIZE, load_reader, patch_rays
from unrenderer.depth_prior import MIN_DEPTH_BLOCKS
from unrenderer.native import NativeReader


RIDGE = "source_ridge_offset"
CONSTANT = "train_constant_offset"
RIDGE_L2 = 0.25
PCA_CHANNELS = 3
CV_FOLDS = 6
HISTORICAL_SHA256 = "c50bb4a132a9da8d11d1f542cd3642a53ed8791ffd0e3efbf55b0730fc94f6cc"
V2_MEDIAN_SHA256 = "05b7f27427fb18d4634b9194826393bafc9154567ba2f876e0acd65576053cfc"
SCALAR_FEATURES = (
    "camera_minus_affine_median_blocks", "affine_foreground_median_blocks", "affine_foreground_iqr_blocks",
    "affine_far_clip_fraction", "foreground_inner_width_fraction", "foreground_inner_height_fraction",
)
FEATURES = (*SCALAR_FEATURES, *(f"v2_foreground_pool_pc_{k}" for k in range(1, PCA_CHANNELS + 1)))


def source_features(camera_depth, affine, valid, encoder, far_limit):
    affine_values = affine[valid]
    q25, q50, q75 = np.quantile(affine_values, (0.25, 0.5, 0.75))
    y, x = np.nonzero(valid)
    x_span = np.diff(np.quantile(x, (0.10, 0.90)))[0] / valid.shape[1]
    y_span = np.diff(np.quantile(y, (0.10, 0.90)))[0] / valid.shape[0]
    scalars = np.asarray((shift_feature(camera_depth, affine, valid), q50, q75 - q25,
                          np.mean(np.isclose(affine_values, far_limit, rtol=0, atol=1e-10)),
                          x_span, y_span), dtype=np.float64)
    foreground = torch.from_numpy(valid).to(torch.float32)
    weights = F.adaptive_avg_pool2d(foreground[None], encoder.shape[:2])[0]
    if not weights.sum() > 0:
        raise ValueError("No predicted foreground overlaps the encoder grid")
    pooled = (encoder.to(torch.float64) * weights[..., None]).sum((0, 1)) / weights.sum()
    return scalars, pooled.numpy()


@torch.no_grad()
def source_frame(rgb, raw, encoder, model, reader, saved, rays, calibration):
    fields = predicted_fields(rgb, model, reader, saved, rays)
    base, valid = fields[3:5]
    depths, _ = substitute_depth(raw, base, valid, calibration)
    affine = depths[GLOBAL]
    features = source_features(base, affine, valid, encoder, calibration["clip_depth_blocks"][1])
    return fields, affine, features


def fit_calibrator(rows):
    scalars, pooled, target = map(np.stack, zip(*[(r["scalars"], r["pooled"], r["target_blocks"]) for r in rows]))
    embedding_mean = pooled.mean(axis=0)
    centered = pooled - embedding_mean
    _, singular, directions = np.linalg.svd(centered, full_matrices=False)
    basis = directions[:PCA_CHANNELS]
    signs = np.sign(basis[np.arange(PCA_CHANNELS), np.abs(basis).argmax(axis=1)])
    scale = singular[:PCA_CHANNELS] / np.sqrt(len(rows) - 1)
    if not np.isfinite(scale).all() or scale.min() < 1e-10:
        raise ValueError("Expected three independent components in the fitting images")
    projection = basis * (signs / scale)[:, None]
    mu = scalars.mean(axis=0)
    sigma = scalars.std(axis=0, ddof=1)
    sigma[sigma < 1e-10] = 1.0
    features = np.column_stack(((scalars - mu) / sigma, centered @ projection.T))
    intercept = float(target.mean())
    ridge = RIDGE_L2 * len(rows) * np.eye(features.shape[1])
    weights = np.linalg.solve(features.T @ features + ridge, features.T @ (target - intercept))
    low, high = np.quantile(target, BIAS_QUANTILES)
    historical = fit_shift(scalars[:, 0], target)
    return dict(feature_names=FEATURES, l2_mean_loss=RIDGE_L2, intercept_blocks=intercept,
                coefficients=weights.tolist(), scalar_mean=mu.tolist(), scalar_std=sigma.tolist(),
                encoder_mean=embedding_mean.tolist(), encoder_projection=projection.tolist(),
                encoder_eigenvalues=(scale ** 2).tolist(), bounds_blocks=[min(float(low), 0), max(float(high), 0)],
                historical=historical)


def source_offset(features, fit):
    scalars, pooled = features
    zs = (scalars - fit["scalar_mean"]) / fit["scalar_std"]
    latent = np.asarray(fit["encoder_projection"]) @ (pooled - fit["encoder_mean"])
    return float(fit["intercept_blocks"] + np.concatenate((zs, latent)) @ fit["coefficients"])


def held_out_family_cv(rows):
    families = sorted({row["family"] for row in rows})
    if len(families) != 24:
        raise ValueError("Expected 24 fitting template families")
    predictions = []
    for fold in range(CV_FOLDS):
        withheld = set(families[fold::CV_FOLDS])
        fit = fit_calibrator([row for row in rows if row["family"] not in withheld])
        historical = fit["historical"]
        for row in rows:
            if row["family"] not in withheld:
                continue
            x = row["scalars"]
            offsets = {
                GLOBAL: 0.0,
                CONSTANT: fit["intercept_blocks"],
                SOURCE: historical["intercept_blocks"] + historical["slope"] * x[0],
                RIDGE: source_offset((x, row["pooled"]), fit),
            }
            applied = {arm: float(np.clip(value, *fit["bounds_blocks"])) for arm, value in offsets.items()}
            predictions.append(dict(id=row["id"], family=row["family"], fold=fold, target_blocks=row["target_blocks"],
                                    predicted_blocks=applied))
    if {row["id"] for row in predictions} != {row["id"] for row in rows} or len(predictions) != len(rows):
        raise ValueError("Each fitting frame needs one out-of-fold prediction")
    errors = {}
    for arm in (GLOBAL, CONSTANT, SOURCE, RIDGE):
        diff = np.asarray([row["predicted_blocks"][arm] - row["target_blocks"] for row in predictions])
        errors[arm] = dict(mean_abs_blocks=float(np.mean(np.abs(diff))), median_abs_blocks=float(np.median(np.abs(diff))),
                           rmse_blocks=float(np.sqrt(np.mean(diff ** 2))), mean_bias_blocks=float(diff.mean()))
    return dict(folds=CV_FOLDS, assignment="sorted families distributed round-robin", errors=errors, frames=predictions)


def checked_shift(affine, valid, requested, bounds):
    floor = MIN_DEPTH_BLOCKS - float(affine[valid].min())
    _, applied = shifted_field(affine, valid, requested, (max(bounds[0], floor), bounds[1]))
    return applied


def load_frozen(camera_run):
    baseline_path = camera_run / "baseline.pt"
    reader_path = camera_run / "camera.pt"
    check_hash(baseline_path, BASELINE_SHA256)
    check_hash(reader_path, CAMERA_SHA256)
    calibration, archived, depth_rows = read_frozen_calibration(camera_run / "calibrated-depth.json")
    baseline = torch.load(baseline_path, weights_only=True, map_location="cpu")
    reader, saved = load_reader(reader_path)
    common_checkpoint_settings(baseline, saved, TRAIN_SHA256)
    model = NativeReader(len(saved["materials"])).eval()
    model.load_state_dict(baseline["weights"])
    rays = patch_rays(saved["size"], np.asarray(saved["intrinsic"]))
    return model, reader, saved, rays, calibration, archived, depth_rows


def run(args):
    start = perf_counter()
    hashes = {role: check_hash(getattr(args, role), expected) for role, expected in (
        ("train", TRAIN_SHA256), ("primary", DEVELOPMENT_SHA256), ("secondary", SECONDARY_SHA256),
        ("historical", HISTORICAL_SHA256), ("v2_median", V2_MEDIAN_SHA256))}
    entries = {role: cohort(getattr(args, role)) for role in ("train", "primary", "secondary")}
    seen = set()
    features, cache_hashes = {}, {}
    for role, count in (("train", 48), ("primary", 16), ("secondary", 16)):
        families = {entry["family"] for entry in entries[role]}
        if len(entries[role]) != count or seen & families:
            raise ValueError("Expected disjoint families across the frozen fitting and development sets")
        seen.update(families)
        features[role], cache_hashes[role] = feature_receipt(args.features / role, entries[role], hashes[role])

    model, reader, saved, rays, calibration, primary_archive, primary_depth = load_frozen(args.camera_run)
    args.train_cache = args.camera_run / "source-depth-train"
    train_depth = load_training_cache(args, entries["train"])
    sec_cache = args.camera_run / "source-depth-secondary"
    secondary_archive, secondary_depth_rows = secondary_receipts(
        sec_cache, args.camera_run / "secondary-depth.json", entries["secondary"])
    historical = read(args.historical)
    median_archive = read(args.v2_median)
    train_reference = {row["id"]: row for row in historical["fit"]["frames"]}

    def source(role, entry, raw_reader):
        name = entry["id"]
        rgb = args.root / "frames" / name / "rgb.png"
        raw = raw_reader(rgb, entry)
        encoder = feature_map(args.features / role, features[role][name], rgb)
        return rgb, *source_frame(rgb, raw, encoder, model, reader, saved, rays, calibration)

    fitting = []
    for entry in entries["train"]:
        rgb, fields, affine, (scalars, pooled) = source("train", entry, lambda rgb, row: secondary_depth(
            args.train_cache, row, rgb, train_depth[row["id"]]))
        _, owners, visible = frame(args.root, entry, "train")
        target, count = target_correction(owners, visible, read_camera(rgb), fields[4], affine)
        previous = train_reference[entry["id"]]
        if (count, target, scalars[0]) != (previous["owners"], previous["correction_target_blocks"],
                                          previous["source_feature_blocks"]):
            raise ValueError(f"Training targets or baseline features changed for {entry['id']}")
        fitting.append(dict(**entry, owners=count, target_blocks=target, scalars=scalars, pooled=pooled))
    fit = fit_calibrator(fitting)
    for name, value in fit["historical"].items():
        if name == "target_shift_training_quantiles":
            continue
        if value != historical["fit"][name]:
            raise ValueError(f"Historical one-feature calibration changed: {name}")
    cv = held_out_family_cv(fitting)
    print(f"Fitted {len(fitting)} frames; family-held-out MAE blocks " +
          json.dumps({arm: result["mean_abs_blocks"] for arm, result in cv["errors"].items()}), flush=True)
    args.out.mkdir(parents=True, exist_ok=False)
    model_path = args.out / "offset-model.json"
    with model_path.open("x", encoding="utf-8") as handle:
        json.dump(dict(
            fit=fit, encoder_model_sha256=V1_MODEL_SHA256, native_baseline_sha256=BASELINE_SHA256,
            camera_sha256=CAMERA_SHA256, affine_calibration_sha256=CALIBRATION_SHA256,
            train_snapshot_sha256=TRAIN_SHA256, feature_cache_sha256=cache_hashes["train"],
        ), handle, indent=2, allow_nan=False)
        handle.write("\n")

    def compare(role, split, raw_reader, archived):
        history = {row["id"]: row for row in historical["folds"][role]["frames"]}
        old_median = median_archive["folds"][role]["foreground_residual_median_blocks"]
        median_hashes = {row["id"]: row["build_sha256"][MEDIAN] for row in median_archive["folds"][role]["frames"]}
        offset_rows = {}

        def arm_source(entry):
            name = entry["id"]
            rgb, fields, affine, features = source(role, entry, raw_reader)
            valid = fields[4]
            scalar, _ = features
            old_fit = fit["historical"]
            request = old_fit["intercept_blocks"] + old_fit["slope"] * scalar[0]
            previous_shift = checked_shift(affine, valid, request, old_fit["source_target_shift_bounds_blocks"])
            if previous_shift != history[name]["source_applied_shift_blocks"]:
                raise ValueError(f"Historical source offset changed for {name}")
            offsets = {SOURCE: previous_shift, MEDIAN: old_median[name]}
            for arm, request in ((CONSTANT, fit["intercept_blocks"]), (RIDGE, source_offset(features, fit))):
                offsets[arm] = checked_shift(affine, valid, request, fit["bounds_blocks"])
            offset_rows[name] = dict(source_features=scalar.tolist(), applied_offsets_blocks=offsets)
            return rgb, fields, affine, {
                arm: torch.full((*valid.shape, 1), offset, dtype=torch.float64)
                for arm, offset in offsets.items()}

        result = evaluate(args, entries[role], split, arm_source, archived, saved,
                          {arm: nn.Identity() for arm in (CONSTANT, SOURCE, MEDIAN, RIDGE)})
        for row in result["frames"]:
            name = row["id"]
            if (row["build_sha256"][SOURCE], row["build_sha256"][MEDIAN]) != (
                    history[name]["build_sha256"][SOURCE], median_hashes[name]):
                raise ValueError(f"Archived per-image control did not replay for {name}")
        result["source_offsets"] = offset_rows
        return result

    folds = {
        "primary": compare("primary", "train", lambda rgb, row: read_development_depth(
            args.camera_run / "v1-full", row, rgb, primary_depth[row["id"]]), primary_archive),
        "secondary": compare("secondary", "validation", lambda rgb, row: secondary_depth(
            sec_cache, row, rgb, secondary_depth_rows[row["id"]]), secondary_archive),
    }
    for role, result in folds.items():
        baseline_order = result["arms"][GLOBAL]["owner_depth"]["near_depth_pair_order"]
        for arm in (CONSTANT, SOURCE, RIDGE):
            if result["arms"][arm]["owner_depth"]["near_depth_pair_order"] != baseline_order:
                raise ValueError(f"{arm} changed local depth order on the {role} fold")
    report = dict(
        artifacts_sha256={**hashes, "features": cache_hashes, "camera": CAMERA_SHA256, "baseline": BASELINE_SHA256,
                          "affine_calibration": CALIBRATION_SHA256, "depth_model": V1_MODEL_SHA256,
                          "train_depth_cache": TRAIN_CACHE_SHA256, "offset_model": digest(model_path)},
        code_sha256={"experiment": digest(Path(__file__)),
                     "scoring": digest(Path(evaluate.__wrapped__.__code__.co_filename)),
                     "frozen_source": digest(Path(predicted_fields.__code__.co_filename))},
        fitting_frames=[{**{k: v for k, v in row.items() if k != "pooled"}, "scalars": row["scalars"].tolist()}
                        for row in fitting],
        fit=dict(features=FEATURES, ridge_l2=RIDGE_L2, clip_quantiles=BIAS_QUANTILES,
                 intercept_blocks=fit["intercept_blocks"], coefficients=fit["coefficients"],
                 bounds_blocks=fit["bounds_blocks"], encoder_eigenvalues=fit["encoder_eigenvalues"]),
        cross_validation=cv, folds=folds, torch=str(torch.__version__), numpy=np.__version__,
        torch_cpu_threads=torch.get_num_threads(), elapsed_seconds=perf_counter() - start)
    with (args.out / "scores.json").open("x", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, allow_nan=False)
        handle.write("\n")


def predict(args):
    model, reader, saved, rays, calibration, _, _ = load_frozen(args.camera_run)
    checkpoint = read(args.checkpoint)
    fit = checkpoint["fit"]
    if list(fit["feature_names"]) != list(FEATURES) or checkpoint["encoder_model_sha256"] != V1_MODEL_SHA256:
        raise ValueError("Unexpected image calibration checkpoint")
    with np.load(args.fields, allow_pickle=False) as data:
        if data["rgb_sha256"].item() != digest(args.image) or data["depth_model_sha256"].item() != V1_MODEL_SHA256:
            raise ValueError("Source depth and features must come from this image and the frozen encoder")
        depth = np.asarray(Image.fromarray(data["depth"].astype(np.float32)).resize((1440, 900), Image.Resampling.BILINEAR))
        raw = depth.astype(np.float64)[SAMPLE_INDEX::PATCH_SIZE, SAMPLE_INDEX::PATCH_SIZE]
        encoder = torch.from_numpy(data["encoder"])
    fields, affine, features = source_frame(args.image, raw, encoder, model, reader, saved, rays, calibration)
    ids, confidence, _, _, valid, ray, rotation = fields
    offset = checked_shift(affine, valid, source_offset(features, fit), fit["bounds_blocks"])
    depth = affine.copy()
    depth[valid] += offset
    build = decode(depth, ray, rotation, ids, confidence, valid, saved["materials"])
    with args.out.open("x", encoding="utf-8") as handle:
        json.dump(dict(offset_blocks=offset, build_sha256=fingerprint(build), build=build), handle, allow_nan=False)
        handle.write("\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    score = commands.add_parser("fit-score")
    for name in ("root", "train", "primary", "secondary", "features", "camera-run", "historical", "v2-median", "out"):
        score.add_argument(f"--{name}", type=Path, required=True)
    standalone = commands.add_parser("predict")
    for name in ("image", "fields", "checkpoint", "camera-run", "out"):
        standalone.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Use a fresh output path")
    torch.set_num_threads(1)
    (run if args.command == "fit-score" else predict)(args)


if __name__ == "__main__":
    main()
