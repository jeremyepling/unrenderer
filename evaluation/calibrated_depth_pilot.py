"""Fit V1 inverse-depth scale on the camera pilot's training frames and score it on fresh families."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image, __version__ as pillow_version
import torch

from evaluation.camera_geometry_oracles import invert
from evaluation.camera_relative_pilot import (DEVELOPMENT_SHA256, TRAIN_SHA256, cohort,
                                              common_checkpoint_settings)
from evaluation.score import score
from evaluation.training_report import summarize, trace
from training.camera_relative import SAMPLE_INDEX
from training.dataset import digest, frame
from unrenderer.camera_relative import (PATCH_SIZE, build_from_centers, load_reader, patch_rays,
                                        predict_maps, world_centers)
from unrenderer.native import NativeReader, native_rgb


BASELINE_SHA256 = "be56fc5b7698c44c0f3e5329cb382dc513f45aa1ae8be92c106bfdb1a9709810"
CAMERA_SHA256 = "64794783a96493ebab27b5a8f170bc9615778e5cdd2b9c92ac099f6da2578c54"
TRAIN_CACHE_SHA256 = "ff0e176031051f2889cbd4dd348536cb92833098ccb9d113762ba13f6d5e8e90"
V1_MODEL_SHA256 = "fcf51f1b230362b28690bb9d1809bf0431f29cad20534e3f589bd7285547f20d"
CLIP_QUANTILES = (0.01, 0.99)


def check_hash(path, expected):
    observed = digest(path)
    if observed != expected:
        raise ValueError(f"Frozen artifact differs: {path}")
    return observed


def load_depth(path, expected):
    check_hash(path, expected)
    with np.load(path, allow_pickle=False) as data:
        raw = data["value"]
    if raw.ndim != 2 or not np.isfinite(raw).all():
        raise ValueError(f"Expected a finite V1 inverse-depth field: {path}")
    native = Image.fromarray(raw.astype(np.float32)).resize((1440, 900), Image.Resampling.BILINEAR)
    return np.asarray(native, dtype=np.float64)[SAMPLE_INDEX::PATCH_SIZE, SAMPLE_INDEX::PATCH_SIZE]


def reference_groups(owners, visible, camera, foreground):
    sampled = owners[SAMPLE_INDEX::PATCH_SIZE, SAMPLE_INDEX::PATCH_SIZE]
    owner_lookup = np.zeros(int(owners.max()) + 1, dtype=np.int64)
    blocks = {}
    for face, block in visible.items():
        owner_lookup[face] = block["id"]
        blocks[block["id"]] = block
    owner_ids = owner_lookup[sampled]
    selected = np.flatnonzero(foreground & (owner_ids != 0))
    selected = selected[np.argsort(owner_ids.ravel()[selected], kind="stable")]
    ids, starts = np.unique(owner_ids.ravel()[selected], return_index=True)
    if not len(ids):
        raise ValueError("No photographed owners overlap the baseline foreground")
    centers = np.asarray([blocks[owner]["xyz_world"] for owner in ids], dtype=np.float64) + 0.5
    depth = (centers - camera["eye_world"]) @ np.asarray(camera["world_to_camera_rotation"])[2]
    if not (np.isfinite(depth) & (depth > 0)).all():
        raise ValueError("Expected finite positive photographed center depths")
    return depth, np.split(selected, starts[1:])


def medians(values, groups):
    flat = values.ravel()
    return np.array([np.median(flat[group]) for group in groups], dtype=np.float64)


def predicted_fields(rgb, baseline, reader, saved, rays):
    confidence, ids = (tensor.numpy() for tensor in baseline(native_rgb(rgb)[None])[0][0].softmax(0).max(0))
    maps = predict_maps(rgb, reader, saved)
    votes = maps["votes"]
    depth = votes[..., 2].astype(np.float64)
    valid = (ids > 0) & np.isfinite(confidence) & np.isfinite(votes).all(axis=-1) & (depth > 0)
    ray = rays + votes[..., :2] / np.where(valid, depth, 1)[..., None]
    if not valid.any():
        raise ValueError(f"No valid baseline foreground for depth calibration: {rgb}")
    return ids, confidence, votes, depth, valid, ray, maps["rotation"]


def image_anchors(depth, inverse_field, valid):
    return float(np.median(inverse_field[valid])), float(np.median(1 / depth[valid]))


def fit_affine(predictor, response):
    slope_intercept, _, rank, _ = np.linalg.lstsq(
        np.column_stack((predictor, np.ones_like(predictor))), response, rcond=None)
    if rank != 2 or not np.isfinite(slope_intercept).all() or slope_intercept[0] <= 0:
        raise ValueError("Expected a finite increasing inverse-depth calibration with rank two")
    return slope_intercept.tolist()


def fit_calibration(owner_rows):
    depth, raw, raw_delta, learned_anchor = np.concatenate(owner_rows).T
    inverse = 1 / depth
    return dict(global_affine=fit_affine(raw, inverse),
                anchored_affine=fit_affine(raw_delta, inverse - learned_anchor),
                clip_depth_blocks=np.quantile(depth, CLIP_QUANTILES).tolist(), owner_votes=len(depth))


def substitute_depth(raw, depth, valid, fit):
    raw_anchor, learned_anchor = image_anchors(depth, raw, valid)
    global_slope, global_offset = fit["global_affine"]
    anchored_slope, anchored_offset = fit["anchored_affine"]
    near, far = fit["clip_depth_blocks"]
    lower, upper = 1 / far, 1 / near
    inverse = {
        "v1_global_affine": global_slope * raw + global_offset,
        "v1_anchored_affine": learned_anchor + anchored_slope * (raw - raw_anchor) + anchored_offset,
        "constant_learned_median": np.full_like(depth, learned_anchor),
    }
    variants = {name: np.where(valid, 1 / np.clip(value, lower, upper), depth)
                for name, value in inverse.items()}
    return {"learned_depth": depth, **variants}, dict(
        foreground_patches=int(valid.sum()), source_inverse_depth_median=raw_anchor,
        learned_inverse_depth_median=learned_anchor,
        clipped_patches={name: int((valid & ((value < lower) | (value > upper))).sum())
                         for name, value in inverse.items()})


def score_build(entry, build, owners, visible):
    result = score(build, visible)
    traced = trace(build, owners, visible, result["registration"])
    truth = {tuple(block["xyz_world"]): block["block_id"] for block in visible.values()}
    return dict(id=entry["id"], family=entry["family"], **result,
                own=sum(own for own, _ in traced.values()),
                own_id=sum(own and material == truth[point] for point, (own, material) in traced.items()))


def load_training_cache(args, train):
    receipt_path = args.train_cache / "receipt.json"
    check_hash(receipt_path, TRAIN_CACHE_SHA256)
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    cached = {row["id"]: row for row in receipt["frames"]}
    if (receipt["snapshot_sha256"] != TRAIN_SHA256 or receipt["model_sha256"] != V1_MODEL_SHA256
            or len(cached) != len(receipt["frames"]) or cached.keys() != {entry["id"] for entry in train}):
        raise ValueError("Training depth cache must use the exact fitting cohort and frozen depth model")
    return cached


def read_camera(rgb):
    return json.loads((rgb.parent / "labels.json").read_text(encoding="utf-8"))["camera"]


@torch.inference_mode()
def analyze(args):
    start = perf_counter()
    torch.set_num_threads(1)
    hashes = {name: check_hash(getattr(args, name), expected) for name, expected in (
        ("train", TRAIN_SHA256), ("development", DEVELOPMENT_SHA256),
        ("baseline", BASELINE_SHA256), ("challenger", CAMERA_SHA256))}
    train, development = cohort(args.train), cohort(args.development)
    if (len(train), len(development)) != (48, 16) or {row["family"] for row in train} & {
            row["family"] for row in development}:
        raise ValueError("Expected 48 fitting frames and 16 disjoint development frames")
    cache = load_training_cache(args, train)

    baseline = torch.load(args.baseline, weights_only=True, map_location="cpu")
    reader, saved = load_reader(args.challenger)
    common_checkpoint_settings(baseline, saved, TRAIN_SHA256)
    model = NativeReader(len(baseline["materials"])).eval()
    model.load_state_dict(baseline["weights"])
    intrinsic = np.asarray(saved["intrinsic"])
    rays = patch_rays(saved["size"], intrinsic)
    owner_rows, fitting_frames = [], []
    for entry in train:
        name = entry["id"]
        rgb, owners, visible = frame(args.root, entry, "train")
        field_receipt = cache[name]
        check_hash(rgb, field_receipt["rgb_sha256"])
        raw = load_depth(args.train_cache / f"{name}.npz", field_receipt["depth_sha256"])
        _, _, _, depth, valid, _, _ = predicted_fields(rgb, model, reader, saved, rays)
        target, groups = reference_groups(owners, visible, read_camera(rgb), valid)
        raw_owner = medians(raw, groups)
        raw_anchor, learned_anchor = image_anchors(depth, raw, valid)
        owner_rows.append(np.column_stack((target, raw_owner, raw_owner - raw_anchor,
                                           np.full_like(target, learned_anchor))))
        fitting_frames.append(dict(id=name, owner_votes=len(target), depth_sha256=field_receipt["depth_sha256"]))
    fit = fit_calibration(owner_rows)
    print(f"Fit two depth calibrations on {fit['owner_votes']} photographed training owners", flush=True)

    rows, diagnostics = {}, []
    for entry in development:
        name = entry["id"]
        rgb = args.root / "frames" / name / "rgb.png"
        fields = args.development_cache / name / "build" / "fields"
        receipt_path = fields / "receipt.json"
        field_receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
        if field_receipt["model_sha256"]["depth"] != V1_MODEL_SHA256:
            raise ValueError(f"Development cache used different V1 weights: {name}")
        check_hash(rgb, field_receipt["source_sha256"])
        field_sha = field_receipt["fields_sha256"]["depth"]
        raw = load_depth(fields / "depth.npz", field_sha)
        ids, confidence, votes, depth, valid, ray, estimated = predicted_fields(rgb, model, reader, saved, rays)
        variants, detail = substitute_depth(raw, depth, valid, fit)

        def build_arms(rotation):
            return {name: build_from_centers(
                world_centers(votes, intrinsic, rotation) if name == "learned_depth" else invert(ray, depth, rotation),
                ids, confidence, baseline["materials"]) for name, depth in variants.items()}

        # The RGB-only arms are fixed before any held-out label files are opened.
        rgb_builds = build_arms(estimated)
        _, owners, visible = frame(args.root, entry, "train")
        camera = read_camera(rgb)
        reference_builds = build_arms(np.asarray(camera["world_to_camera_rotation"]))
        for pose, builds in (("rgb_pose", rgb_builds), ("true_pose", reference_builds)):
            for arm, build in builds.items():
                rows.setdefault(pose, {}).setdefault(arm, []).append(score_build(entry, build, owners, visible))
        target, groups = reference_groups(owners, visible, camera, valid)
        detail["owner_depth_errors"] = {}
        for arm, variant in variants.items():
            errors = medians(variant, groups) - target
            detail["owner_depth_errors"][arm] = dict(
                owner_count=len(errors), within_half_block=int((np.abs(errors) <= 0.5).sum()),
                median_absolute_error_blocks=float(np.median(np.abs(errors))),
                median_bias_blocks=float(np.median(errors)))
        diagnostics.append(dict(id=name, family=entry["family"], depth_sha256=field_sha,
                                depth_receipt_sha256=digest(receipt_path), **detail))
        print(f"Scored {name}", flush=True)

    families = sorted({entry["family"] for entry in development})
    return dict(
        scope="Train-fitted source-only depth substitution; reference rotation is a labelled diagnostic only.",
        artifact_sha256={**hashes, "train_cache_receipt": TRAIN_CACHE_SHA256, "v1_depth_model": V1_MODEL_SHA256},
        code_sha256={name: digest(Path(operation.__code__.co_filename)) for name, operation in {
            "calibration": analyze, "back_projection": invert, "camera_reader": predict_maps,
            "capture_reader": frame, "scorer": score, "ownership": trace}.items()},
        fit=dict(**fit, coefficient_order=["slope", "intercept"], frames=fitting_frames,
                 clip_training_depth_quantiles=CLIP_QUANTILES,
                 weighting="One equally weighted median raw inverse-depth observation per reference owner and frame, "
                           "using patches in valid baseline predicted foreground.",
                 global_formula="inverse_z = slope * v1_raw + intercept",
                 anchored_formula="inverse_z = median(1 / learned_z) + slope * (v1_raw - median(v1_raw)) + intercept",
                 anchors="Per-image medians on valid baseline predicted foreground. Constant control uses the "
                         "same learned inverse-depth median and train-derived clip.",
                 resampling="Bilinear to native RGB dimensions, then use the same patch center as the camera reader."),
        scoring="Compare both orientations using the same source ray, baseline foreground, confidence and material "
                "IDs. The common scorer aligns each build with a single translation.",
        arms={pose: {arm: dict(**summarize(items), frames=items, families={
            family: summarize([item for item in items if item["family"] == family]) for family in families})
            for arm, items in arms.items()} for pose, arms in rows.items()},
        development_depth_diagnostics=diagnostics, elapsed_seconds=perf_counter() - start,
        numpy=np.__version__, pillow=pillow_version, torch=str(torch.__version__),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "train", "development", "baseline", "challenger", "train-cache",
                 "development-cache", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Use a fresh output path")
    result = analyze(args)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
