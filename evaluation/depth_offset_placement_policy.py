"""Fit a small scalar-bank policy to training placement outcomes, then grade frozen source choices."""

import argparse
from collections import Counter
from functools import partial
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import torch

from evaluation.calibrated_depth_pilot import (
    BASELINE_SHA256, CAMERA_SHA256, TRAIN_CACHE_SHA256, check_hash, load_training_cache, read_camera,
)
from evaluation.calibrated_depth_support import CALIBRATION_SHA256, read_development_depth
from evaluation.camera_relative_pilot import DEVELOPMENT_SHA256, TRAIN_SHA256, cohort
from evaluation.depth_offset_headroom import (
    BASE, MEDIAN_ARCHIVE_SHA, OFFSET_LEVELS, POLICIES, SCORE_COLUMNS, build_with_support, reference_ray,
    score_options, select, translation,
)
from evaluation.depth_prior_pilot import budget_filters, fixed_score, read, secondary_depth, secondary_receipts
from evaluation.frozen_depth_feature_probe import feature_map, feature_receipt
from evaluation.image_depth_calibration import (
    CV_FOLDS, FEATURES, fit_calibrator, load_frozen, source_frame, source_offset,
)
from evaluation.pretrained_depth_global_shift import shifted_field, target_correction
from evaluation.secondary_depth_check import SECONDARY_SHA256
from evaluation.training_report import summarize
from training.dataset import digest, frame


BASE_ARM = "frozen_affine"
CONSTANT = "training_mean_gain"
DEPTH = "depth_target_ridge_snapped"
PLACEMENT = "placement_target_ridge"
ORACLE = "reference_placement_chooser"
ARMS = (BASE_ARM, CONSTANT, DEPTH, PLACEMENT)
TARGET_POLICY = "equal_ordinary"
CHOICE = "best_owner_id_no_extra_increase"
RIDGE_L2 = 2.0
MIN_GAIN = .001


def utility(row, keys):
    scores = row["scores"][TARGET_POLICY]
    baseline = scores[BASE]
    owners = baseline["correct"] + baseline["missing"]
    return np.asarray([
        (outcome["own_id"] - baseline["own_id"] if outcome["extras"] <= baseline["extras"]
         else min(-1, outcome["own_id"] - baseline["own_id"])) / owners
        for outcome in (scores[key] for key in keys)
    ])


def transform(scalars, pooled, fit):
    scaled = (scalars - fit["scalar_mean"]) / fit["scalar_std"]
    latent = np.asarray(fit["encoder_projection"]) @ (pooled - fit["encoder_mean"])
    return np.concatenate((scaled, latent))


def fit_policy(rows, keys):
    counts = Counter(row["family"] for row in rows)
    if set(counts.values()) != {2}:
        raise ValueError("Expected exactly two equally weighted images in each fitting family")
    same_features = fit_calibrator(rows)
    x = np.stack([transform(row["scalars"], row["pooled"], same_features) for row in rows])
    y = np.stack([utility(row, keys) for row in rows])
    mu, mean = x.mean(0), y.mean(0)
    centered = x - mu
    ridge = RIDGE_L2 * len(rows) * np.eye(x.shape[1])
    beta = np.linalg.solve(centered.T @ centered + ridge, centered.T @ (y - mean))
    if np.any(y[:, 0]) or np.any(beta[:, 0]):
        raise ValueError("Affine must have exactly zero training gain")
    return dict(features=same_features, feature_center=mu.tolist(), constant=mean.tolist(), coefficients=beta.tolist())


def choose(predicted, offsets):
    key = max(predicted, key=lambda key: (predicted[key], -abs(offsets[key]), key == BASE))
    return key if predicted[key] > MIN_GAIN else BASE


def predict(row, fit, keys):
    fields = row["scalars"], row["pooled"]
    offsets = row["offsets_blocks"]
    state = fit["features"]
    features = transform(*fields, state) - fit["feature_center"]
    constant = dict(zip(keys, fit["constant"], strict=True))
    estimate = np.asarray(fit["constant"]) + features @ np.asarray(fit["coefficients"])
    gains = dict(zip(keys, estimate.tolist(), strict=True))
    target = float(np.clip(source_offset(fields, state), *state["bounds_blocks"]))
    snapped = min(keys, key=lambda key: (abs(target - offsets[key]), abs(offsets[key]), key != BASE))
    return dict(**{key: row[key] for key in ("id", "family", "frame_sha256", "depth_sha256", "offsets_blocks")},
                choices={BASE_ARM: BASE, CONSTANT: choose(constant, offsets), DEPTH: snapped,
                         PLACEMENT: choose(gains, offsets)},
                predicted_placement_gain=gains, requested_depth_target_offset=target)


def decode_bank(affine, fields, grid, bounds, saved, rgb, entry, root):
    ids, confidence, _, _, valid, ray, pose = fields
    decode = partial(build_with_support, ids=ids, confidence=confidence, valid=valid, materials=saved["materials"])
    builds, support, applied = {}, {}, {}
    for key, offset in grid.items():
        depth, applied[key] = shifted_field(affine, valid, offset, bounds)
        builds[key], support[key] = decode(depth, ray, pose)
    # Training reference-only arms reproduce the development oracle's equal-output budget.
    _, owners, visible = frame(root, entry, "train")
    camera = read_camera(rgb)
    target, photographed = target_correction(owners, visible, camera, valid, affine)
    median, _ = shifted_field(affine, valid, target, bounds)
    exact_pose = np.asarray(camera["world_to_camera_rotation"])
    exact_ray = reference_ray(owners, visible, valid, ray, camera, exact_pose)
    for key, (depth, read_ray, rotation) in {
        "median": (median, ray, pose), "pose": (affine, ray, exact_pose), "ray": (affine, exact_ray, pose),
        "pose_ray": (affine, exact_ray, exact_pose), "pose_ray_median": (median, exact_ray, exact_pose),
    }.items():
        builds[key], support[key] = decode(depth, read_ray, rotation)
    count, filters, _ = budget_filters(builds, support)
    truth = {tuple(block["xyz_world"]): block["block_id"] for block in visible.values()}
    baseline = fixed_score(entry, builds[BASE], owners, visible, truth, translation(builds[BASE], truth))
    scores = score_options(entry, {key: builds[key] for key in grid}, filters, owners, visible, truth, baseline)
    return scores, applied, count, target, photographed


def grouped_cv(rows, keys):
    families = sorted({row["family"] for row in rows})
    if len(families) != 24:
        raise ValueError("Expected 24 frozen training families")
    outputs = []
    for fold in range(CV_FOLDS):
        held = set(families[fold::CV_FOLDS])
        fitted = fit_policy([row for row in rows if row["family"] not in held], keys)
        outputs.extend(dict(**predict(row, fitted, keys), fold=fold) for row in rows if row["family"] in held)
    if Counter(row["id"] for row in outputs) != Counter(row["id"] for row in rows):
        raise ValueError("Every training image must be predicted from an independent family fit")
    return outputs


def grade(predictions, reference, keys):
    rows = []
    for prediction in predictions:
        previous = reference[prediction["id"]]
        if any(prediction[field] != previous[field] for field in ("family", "frame_sha256", "depth_sha256")):
            raise ValueError(f"Candidate provenance changed on {prediction['id']}")
        offsets = {key: previous["offsets_blocks"][key] for key in keys}
        if offsets != prediction["offsets_blocks"]:
            raise ValueError(f"The applied offset bank changed on {prediction['id']}")
        candidates = previous["scores"]
        oracle = select(keys, candidates[TARGET_POLICY], CHOICE, offsets)
        choices = {**prediction["choices"], ORACLE: oracle}
        rows.append(dict(id=prediction["id"], family=prediction["family"], choices=choices,
                         **({"fold": prediction["fold"]} if "fold" in prediction else {}),
                         scores={mode: {arm: candidates[mode][key] for arm, key in choices.items()} for mode in POLICIES}))
    summary = {}
    for policy in POLICIES:
        families = sorted({row["family"] for row in rows})
        summary[policy] = {}
        for arm in (*ARMS, ORACLE):
            paired = [(row["scores"][policy][BASE_ARM], row["scores"][policy][arm]) for row in rows]
            summary[policy][arm] = dict(
                **summarize([after for _, after in paired]),
                families={family: summarize([row["scores"][policy][arm] for row in rows if row["family"] == family])
                          for family in families},
                more_extras_images=sum(after["extras"] > before["extras"] for before, after in paired),
                more_own_id_images=sum(after["own_id"] > before["own_id"] for before, after in paired),
                fewer_own_id_images=sum(after["own_id"] < before["own_id"] for before, after in paired),
            )
    return dict(frames=rows, scores=summary, choices={arm: Counter(row["choices"][arm] for row in rows)
                                                     for arm in (*ARMS, ORACLE)})


def read_reference(receipt_path, grid, hashes):
    oracle = read(receipt_path)
    if oracle["offsets_blocks"] != grid or any(oracle["artifact_sha256"][role] != hashes[role]
                                             for role in ("primary", "secondary")):
        raise ValueError("Use the matched held-out placement oracle and candidate bank")
    columns = oracle["score_columns"]
    if tuple(columns) != SCORE_COLUMNS:
        raise ValueError("Unexpected placement oracle scoring schema")
    return {role: {frame["id"]: dict(**frame, scores={mode: {
        key: dict(zip(columns, frame["candidate_scores"][key][mode], strict=True)) for key in grid
    } for mode in POLICIES}) for frame in data["frames"]} for role, data in oracle["folds"].items()}


def write(path, value):
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, separators=(",", ":"), allow_nan=False)
        stream.write("\n")


@torch.inference_mode()
def run(args):
    start = perf_counter()
    torch.set_num_threads(1)
    hashes = {role: check_hash(getattr(args, role), expected) for role, expected in (
        ("train", TRAIN_SHA256), ("primary", DEVELOPMENT_SHA256), ("secondary", SECONDARY_SHA256),
        ("historical", MEDIAN_ARCHIVE_SHA))}
    manifests = {role: cohort(getattr(args, role)) for role in ("train", "primary", "secondary")}
    family_sets = [{entry["family"] for entry in manifest} for manifest in manifests.values()]
    if list(map(len, manifests.values())) != [48, 16, 16] or len(set.union(*family_sets)) != 40:
        raise ValueError("Expected the frozen 48/16/16 family-disjoint cohort")
    source_cache, feature_checksums = {}, {}
    for role, entries in manifests.items():
        source_cache[role], feature_checksums[role] = feature_receipt(args.features / role, entries, hashes[role])
    model, reader, saved, rays, calibration, _, primary_depth = load_frozen(args.camera_run)
    historical = read(args.historical)
    targets = {row["id"]: row for row in historical["fit"]["frames"]}
    bounds = tuple(historical["fit"]["source_target_shift_bounds_blocks"])
    grid = {f"offset_{i:02}": value for i, value in enumerate((*OFFSET_LEVELS, *bounds))}
    args.train_cache = args.camera_run / "source-depth-train"
    secondary_cache = args.camera_run / "source-depth-secondary"
    train_depth = load_training_cache(args, manifests["train"])
    _, secondary_metadata = secondary_receipts(secondary_cache, args.camera_run / "secondary-depth.json",
                                                manifests["secondary"])
    caches = {"train": (train_depth, args.train_cache, secondary_depth),
              "primary": (primary_depth, args.camera_run / "v1-full", read_development_depth),
              "secondary": (secondary_metadata, secondary_cache, secondary_depth)}

    def source(role, entry):
        name = entry["id"]
        rgb = args.root / "frames" / name / "rgb.png"
        metadata, cache, read_depth = caches[role]
        provenance = metadata[name]
        raw = read_depth(cache, entry, rgb, provenance)
        encoder = feature_map(args.features / role, source_cache[role][name], rgb)
        fields, affine, (scalars, pooled) = source_frame(rgb, raw, encoder, model, reader, saved, rays, calibration)
        return rgb, fields, affine, dict(**entry, depth_sha256=provenance["depth_sha256"], scalars=scalars, pooled=pooled)

    fitting = []
    for i, entry in enumerate(manifests["train"], 1):
        rgb, fields, affine, row = source("train", entry)
        scores, offsets, count, target, photographed = decode_bank(
            affine, fields, grid, bounds, saved, rgb, entry, args.root)
        original = targets[entry["id"]]
        if (target, photographed, row["scalars"][0]) != (original["correction_target_blocks"], original["owners"],
                                                       original["source_feature_blocks"]):
            raise ValueError(f"Replayed training features or targets changed for {entry['id']}")
        fitting.append(dict(**row, offsets_blocks=offsets, scores=scores, target_blocks=target, equal_output_count=count))
        if i % 8 == 0:
            print(f"Train-only placement bank {i}/{len(manifests['train'])}", flush=True)
    cv = grouped_cv(fitting, grid)
    fitted = fit_policy(fitting, grid)
    print("Six held-out-family training fits and the final 48-image fit finished", flush=True)
    write(args.out / "policy-model.json", dict(grid=grid, features=FEATURES, l2=RIDGE_L2, threshold=MIN_GAIN,
                                              fit=fitted, train_sha256=hashes["train"],
                                              feature_cache_sha256=feature_checksums["train"]))
    predictions = {}
    for role in ("primary", "secondary"):
        predictions[role] = []
        for entry in manifests[role]:
            _, fields, affine, row = source(role, entry)
            row["offsets_blocks"] = {key: shifted_field(affine, fields[4], requested, bounds)[1]
                                     for key, requested in grid.items()}
            predictions[role].append(predict(row, fitted, grid))
    source_path = args.out / "source-selections.json"
    write(source_path, dict(source_only=True, grid=grid, training_cv=cv, development=predictions))
    print("Frozen source predictions saved; reading the held-out outcome receipt", flush=True)
    references = read_reference(args.oracle, grid, hashes)
    scores = {"training_cv": grade(cv, {row["id"]: row for row in fitting}, grid), **{
        role: grade(predictions[role], references[role], grid) for role in predictions
    }}
    return dict(scope="Exploratory placement-target linear bank policy, CPU only. The nine source inputs, learned "
                      "feature transformations and 48 training captures match the depth target calibrator.",
                training_target="Exact photographed ID delta over affine per visible owner using equal output and "
                                "ordinary registration. An option with more extras receives at most minus one ID.",
                threshold=MIN_GAIN, l2_mean_loss=RIDGE_L2, training_frames=48, training_families=24,
                cv="Six fixed folds across sorted families; redo PCA, scaler, target constants and both regressions "
                   "within each fit. Every training family contributes exactly two equally weighted images.",
                equal_count="Same per-frame count as the reference oracle (minimum across 13 offsets plus median, "
                            "pose, ray, pose+ray and pose+ray+median). Every policy is scored with the same chosen offset.",
                artifacts_sha256={**hashes, "features": feature_checksums, "camera": CAMERA_SHA256,
                                  "baseline": BASELINE_SHA256, "calibration": CALIBRATION_SHA256,
                                  "train_depth_cache": TRAIN_CACHE_SHA256, "oracle": digest(args.oracle),
                                  "source_selections": digest(source_path), "model": digest(args.out / "policy-model.json"),
                                  "evaluator": digest(Path(__file__))},
                offsets_blocks=grid, scores=scores, elapsed_seconds=perf_counter() - start)


def self_test():
    base = dict(correct=50, missing=50, own_id=3, extras=40)
    scores = {BASE: base, "eligible": dict(base, own_id=5), "too_many": dict(base, own_id=13, extras=41)}
    np.testing.assert_allclose(utility(dict(scores={TARGET_POLICY: scores}), scores), [0, .02, -.01])
    offsets = {BASE: 0., "eligible": 1., "too_many": 2.}
    assert choose({BASE: 0, "eligible": MIN_GAIN}, offsets) == BASE
    assert choose({BASE: 0, "eligible": .005, "too_many": .005}, offsets) == "eligible"


def main():
    if sys.argv[1:] == ["--self-test"]:
        self_test()
        print("Scalar policy utility, no-extra penalty, abstention and tie controls passed")
        return
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "camera-run", "features", "oracle", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    for role, basename in (("train", "train"), ("primary", "development"), ("secondary", "secondary")):
        parser.add_argument("--" + role, type=Path, default=Path(f"datasets/camera-relative/{basename}.json"))
    parser.add_argument("--historical", type=Path,
                        default=Path("experiments/pretrained-depth-prior/depth-global-shift.json"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    write(args.out / "scores.json", run(args))


if __name__ == "__main__":
    main()
