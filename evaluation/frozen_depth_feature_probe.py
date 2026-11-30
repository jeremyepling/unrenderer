"""Compare native RGB and Depth Anything V2 spatial features over frozen affine depth."""

import argparse
from collections import Counter, defaultdict
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from evaluation.cache_frozen_depth_features import CHANNELS, ENCODER_FEATURE, PATCH_SIZE as ENCODER_PATCH
from evaluation.calibrated_depth_pilot import (
    BASELINE_SHA256, CAMERA_SHA256, TRAIN_CACHE_SHA256, V1_MODEL_SHA256, check_hash, invert,
    load_depth, load_training_cache, predicted_fields, read_camera, reference_groups, score_build,
    substitute_depth,
)
from evaluation.calibrated_depth_support import (
    CALIBRATION_SHA256, read_development_depth, read_frozen_calibration,
)
from evaluation.camera_relative_pilot import DEVELOPMENT_SHA256, TRAIN_SHA256, cohort, common_checkpoint_settings
from evaluation.depth_prior_pilot import (
    CONTROLS, budget_filters, depth_rows, fixed_score, read, report_depth, report_placement,
    secondary_depth, secondary_receipts,
)
from evaluation.depth_prior_vote_spread import rounded_votes
from evaluation.material_swap import fingerprint
from evaluation.secondary_depth_check import SECONDARY_SHA256
from evaluation.v1_hybrid_pilot import winner_support
from training.camera_relative import SAMPLE_INDEX
from training.dataset import digest, frame
from training.depth_prior_pilot import LEARNING_RATE, SMOOTH_L1_BETA_BLOCKS
from unrenderer.camera_relative import (
    PATCH_SAMPLE_CENTER, PATCH_SIZE, build_from_centers, load_reader, patch_rays, world_centers,
)
from unrenderer.depth_prior import MIN_DEPTH_BLOCKS, depth_features
from unrenderer.native import NativeReader, native_rgb


AFFINE = "v1_global_affine"
REPRESENTATIONS = ("native_rgb_residual", "depth_anything_v2_residual")
PCA_WIDTH = 16
HIDDEN_WIDTH = 16
PCA_SAMPLE_GRID = (12, 20)


def feature_receipt(folder, entries, snapshot_sha):
    receipt_path = folder / "receipt.json"
    receipt = read(receipt_path)
    if (receipt["snapshot_sha256"], receipt["model_sha256"], receipt["feature"],
            receipt["channels"], receipt["patch_size"]) != (
            snapshot_sha, V1_MODEL_SHA256, ENCODER_FEATURE, CHANNELS, ENCODER_PATCH):
        raise ValueError(f"Unexpected feature cache: {folder}")
    rows = {row["id"]: row for row in receipt["frames"]}
    if len(rows) != len(receipt["frames"]) or rows.keys() != {entry["id"] for entry in entries}:
        raise ValueError(f"Feature cache does not match the split: {folder}")
    if any(rows[entry["id"]]["frame_sha256"] != entry["frame_sha256"] for entry in entries):
        raise ValueError(f"Feature cache refers to different frame receipts: {folder}")
    return rows, digest(receipt_path)


def feature_map(folder, entry, rgb):
    check_hash(rgb, entry["rgb_sha256"])
    path = folder / f"{entry['id']}.npy"
    check_hash(path, entry["feature_sha256"])
    feature = np.load(path, allow_pickle=False)
    shape = (*(side // ENCODER_PATCH for side in entry["input_shape"][-2:]), CHANNELS)
    if feature.shape != shape or feature.dtype != np.float32 or not np.isfinite(feature).all():
        raise ValueError(f"Invalid encoder feature grid: {path}")
    return torch.from_numpy(feature)


def sampling_grid(size):
    width, height = size
    y, x = torch.meshgrid(torch.arange(height), torch.arange(width), indexing="ij")
    x = 2 * (x * PATCH_SIZE + PATCH_SAMPLE_CENTER) / (width * PATCH_SIZE) - 1
    y = 2 * (y * PATCH_SIZE + PATCH_SAMPLE_CENTER) / (height * PATCH_SIZE) - 1
    return torch.stack((x, y), dim=-1)


def sample_encoder(features, grid):
    sampled = F.grid_sample(features.permute(2, 0, 1)[None], grid[None], mode="bilinear",
                            align_corners=False, padding_mode="border")
    return sampled[0].permute(1, 2, 0)


@torch.no_grad()
def native_fields(rgb, model, camera, saved, rays):
    captured = []
    hook = model.head[1].register_forward_hook(lambda _module, _inputs, result: captured.append(result[0]))
    try:
        values = predicted_fields(rgb, model, camera, saved, rays)
    finally:
        hook.remove()
    native, = captured
    return values, native.permute(1, 2, 0).contiguous()


def fit_projection(rows):
    sample = torch.cat(rows).numpy().astype(np.float64)
    mean = sample.mean(axis=0)
    centered = sample - mean
    eigenvalues, axes = np.linalg.eigh(centered.T @ centered / (len(centered) - 1))
    order = np.argsort(eigenvalues)[-PCA_WIDTH:][::-1]
    scale = np.sqrt(eigenvalues[order])
    if not np.isfinite(scale).all() or scale.min() < 1e-8:
        raise ValueError("Fitting PCA has insufficient rank for the fixed channel budget")
    basis = axes[:, order]
    signs = np.sign(basis[np.abs(basis).argmax(axis=0), np.arange(PCA_WIDTH)])
    return dict(mean=torch.from_numpy(mean.astype(np.float32)),
                basis=torch.from_numpy((basis * signs / scale).astype(np.float32)),
                eigenvalues=eigenvalues[order].tolist(), fit_samples=len(sample))


def project(feature, fit):
    return (feature - fit["mean"]) @ fit["basis"]


def fit_projections(root, entries, feature_dir, feature_rows, model, camera, saved, rays, grid):
    h, w = grid.shape[:2]
    ys = torch.linspace(0, h - 1, PCA_SAMPLE_GRID[0]).round().long()
    xs = torch.linspace(0, w - 1, PCA_SAMPLE_GRID[1]).round().long()
    sampled = {arm: [] for arm in REPRESENTATIONS}
    for entry in entries:
        name = entry["id"]
        rgb = root / "frames" / name / "rgb.png"
        encoder = feature_map(feature_dir, feature_rows[name], rgb)
        _, native = native_fields(rgb, model, camera, saved, rays)
        sampled[REPRESENTATIONS[0]].append(native[ys[:, None], xs].reshape(-1, native.shape[-1]))
        sampled[REPRESENTATIONS[1]].append(sample_encoder(
            encoder, grid[ys[:, None], xs]).reshape(-1, encoder.shape[-1]))
    return {arm: fit_projection(rows) for arm, rows in sampled.items()}


def prepare(args, entry, role, depth, feature_rows, model, camera, saved, rays, grid, fit, projections):
    rgb = args.root / "frames" / entry["id"] / "rgb.png"
    raw = depth(rgb, entry)
    fields, native = native_fields(rgb, model, camera, saved, rays)
    ids, confidence, votes, base, valid, ray, rotation = fields
    frozen, _ = substitute_depth(raw, base, valid, fit)
    affine = frozen[AFFINE]
    if affine[valid].min() < MIN_DEPTH_BLOCKS:
        raise ValueError("The zero-residual clamp would change the calibrated depth control")
    shared = depth_features(native_rgb(rgb), votes, ray, confidence, rotation, raw,
                            dict(depth_offset=saved["depth_offset"], calibration=fit))[..., 3:]
    encoder = feature_map(args.features / role, feature_rows[entry["id"]], rgb)
    rgb_fit, encoder_fit = (projections[arm] for arm in REPRESENTATIONS)
    encoded = sample_encoder(project(encoder, encoder_fit), grid)
    inputs = {
        REPRESENTATIONS[0]: torch.cat((shared, project(native, rgb_fit)), dim=-1),
        REPRESENTATIONS[1]: torch.cat((shared, encoded), dim=-1),
    }
    if any(not torch.isfinite(values[valid]).all() for values in inputs.values()):
        raise ValueError(f"Nonfinite source feature on valid foreground: {entry['id']}")
    return rgb, fields, affine, inputs


def prepare_training(args, entries, source):
    samples, support = [], []
    for entry in entries:
        rgb, fields, affine, inputs = source(entry)
        valid = fields[4]
        _, owners, visible = frame(args.root, entry, "train")
        target, groups = reference_groups(owners, visible, read_camera(rgb), valid)
        positions = np.concatenate(groups)
        counts = np.asarray([len(group) for group in groups])
        samples.append((
            {arm: val.flatten(0, 1)[positions] for arm, val in inputs.items()},
            torch.from_numpy(affine.ravel()[positions].astype(np.float32)),
            torch.from_numpy(np.repeat(target, counts).astype(np.float32)),
            torch.from_numpy(np.repeat(1 / counts, counts).astype(np.float32)),
        ))
        support.append(dict(**entry, owners=len(groups), patches=len(positions)))
    return samples, support


def train(samples, support, epochs, seed, shuffle_seed):
    width = samples[0][0][REPRESENTATIONS[0]].shape[-1]
    torch.manual_seed(seed)
    initial = nn.Sequential(nn.Linear(width, HIDDEN_WIDTH), nn.ReLU(), nn.Linear(HIDDEN_WIDTH, 1))
    nn.init.zeros_(initial[-1].weight)
    nn.init.zeros_(initial[-1].bias)
    initial_sha = sha256(b"".join(value.numpy().tobytes() for value in initial.state_dict().values())).hexdigest()
    heads = {arm: deepcopy(initial) for arm in REPRESENTATIONS}
    optimizers = {arm: torch.optim.Adam(head.parameters(), lr=LEARNING_RATE) for arm, head in heads.items()}
    average_owners = sum(row["owners"] for row in support) / len(support)
    order = torch.Generator().manual_seed(shuffle_seed)
    curve = []
    for epoch in range(1, epochs + 1):
        sums = dict.fromkeys(REPRESENTATIONS, 0.0)
        for index in torch.randperm(len(samples), generator=order).tolist():
            inputs, base, target, weights = samples[index]
            for arm, head in heads.items():
                predicted = (base + head(inputs[arm]).squeeze(-1)).clamp_min(MIN_DEPTH_BLOCKS)
                errors = F.smooth_l1_loss(predicted, target, beta=SMOOTH_L1_BETA_BLOCKS, reduction="none")
                loss = (weights * errors).sum() / average_owners
                optimizers[arm].zero_grad()
                loss.backward()
                optimizers[arm].step()
                sums[arm] += float(loss.detach())
        curve.append(dict(epoch=epoch, **{arm: total / len(samples) for arm, total in sums.items()}))
        if epoch in (1, epochs) or epoch % 5 == 0:
            print(json.dumps(curve[-1]), flush=True)
    return heads, initial_sha, curve


def candidate_hits(centers, valid, ids, confidence, owners, visible, camera, registration, materials):
    _, positions = rounded_votes(centers, valid, confidence)
    _, groups = reference_groups(owners, visible, camera, valid)
    sampled = owners[SAMPLE_INDEX::PATCH_SIZE, SAMPLE_INDEX::PATCH_SIZE].ravel()
    blocks = [visible[int(sampled[group[0]])] for group in groups]
    counts = np.asarray([len(group) for group in groups])
    starts = np.r_[0, counts.cumsum()[:-1]]
    indexes = np.concatenate(groups)
    coordinates = np.stack([block["xyz_world"] for block in blocks]) - registration
    correct = (positions[indexes] == np.repeat(coordinates, counts, axis=0)).all(axis=-1)
    expected_ids = np.asarray([materials.get(block["block_id"], -1) for block in blocks])
    typed = correct & (ids.ravel()[indexes] == np.repeat(expected_ids, counts))
    return dict(owners=len(groups), any_exact_xyz=int(np.logical_or.reduceat(correct, starts).sum()),
                any_exact_xyz_and_id=int(np.logical_or.reduceat(typed, starts).sum()))


@torch.no_grad()
def evaluate(args, entries, split, source, archived, saved, heads):
    placement, owner_depth, candidates = defaultdict(list), defaultdict(list), defaultdict(list)
    receipts = []
    material_index = {material: index + 1 for index, material in enumerate(saved["materials"])}
    intrinsic = np.asarray(saved["intrinsic"])
    for entry in entries:
        name = entry["id"]
        rgb, fields, affine, inputs = source(entry)
        ids, confidence, votes, base, valid, ray, rotation = fields
        depths = dict(learned_depth=base, v1_global_affine=affine)
        for arm, head in heads.items():
            depth = affine.copy()
            depth[valid] = np.maximum(MIN_DEPTH_BLOCKS, depth[valid] + head(inputs[arm][valid]).squeeze(-1).numpy())
            depths[arm] = depth
        centers = {arm: (world_centers(votes, intrinsic, rotation) if arm == "learned_depth"
                         else invert(ray, depth, rotation)) for arm, depth in depths.items()}
        for arm, points in centers.items():
            if not np.array_equal(valid, (ids > 0) & np.isfinite(confidence) & np.isfinite(points).all(-1)):
                raise ValueError(f"{arm} changed common valid support on {name}")
        builds = {arm: build_from_centers(points, ids, confidence, saved["materials"])
                  for arm, points in centers.items()}
        support = {arm: winner_support(build, centers[arm], ids, confidence) for arm, build in builds.items()}
        budget, limited, _ = budget_filters(builds, support)
        builds_sha = {arm: fingerprint(build) for arm, build in builds.items()}

        # Read scoring labels only after source fields, filtering and candidates are fixed.
        _, owners, visible = frame(args.root, entry, split)
        camera = read_camera(rgb)
        truth = {tuple(block["xyz_world"]): block["block_id"] for block in visible.values()}
        ordinary = {arm: score_build(entry, build, owners, visible) for arm, build in builds.items()}
        for control in CONTROLS:
            row = ordinary[control]
            if dict(row, registration=list(row["registration"])) != archived[control][name]:
                raise ValueError(f"Frozen control changed on {name}: {control}")
        common_shift = ordinary[AFFINE]["registration"]
        depths_by_arm, owner_patches = depth_rows(depths, valid, owners, visible, camera)
        for arm, build in builds.items():
            row = ordinary[arm]
            equal_count = limited[arm]["equal_output_count"]
            placement[arm, "ordinary"].append(row)
            for mode, candidate, shift in (
                    ("equal_output", equal_count, row["registration"]),
                    ("affine_shift", build, common_shift),
                    ("equal_output_affine_shift", equal_count, common_shift)):
                placement[arm, mode].append(fixed_score(entry, candidate, owners, visible, truth, shift))
            owner_depth[arm].append((entry, *depths_by_arm[arm]))
            for mode, shift in (("ordinary_shift", row["registration"]), ("affine_shift", common_shift)):
                audit = candidate_hits(centers[arm], valid, ids, confidence, owners, visible, camera, shift, material_index)
                candidates[arm, mode].append(dict(id=name, family=entry["family"], **audit))
        receipts.append(dict(**entry, source_foreground=int(valid.sum()), photographed_patches=owner_patches,
                             equal_output_count=budget, build_sha256=builds_sha))
        print(f"{split} {name}: frozen controls reproduced", flush=True)

    def candidate_rollup(rows):
        totals = Counter()
        for row in rows:
            totals.update({key: row[key] for key in ("owners", "any_exact_xyz", "any_exact_xyz_and_id")})
        return dict(**totals, frames=rows)

    return dict(producer_split=split, frames=receipts, arms={
        arm: dict(
            owner_depth=report_depth(owner_depth[arm]),
            candidate_owners={mode: candidate_rollup(rows) for (source, mode), rows in candidates.items()
                              if source == arm},
            builds={mode: report_placement(rows) for (source, mode), rows in placement.items()
                    if source == arm},
        )
        for arm in (*CONTROLS, *heads)
    })


def run(args):
    start = perf_counter()
    torch.set_num_threads(1)
    hashes = {name: check_hash(getattr(args, name), expected) for name, expected in (
        ("train", TRAIN_SHA256), ("primary", DEVELOPMENT_SHA256), ("secondary", SECONDARY_SHA256),
        ("baseline", BASELINE_SHA256), ("challenger", CAMERA_SHA256), ("calibration", CALIBRATION_SHA256))}
    train_entries, primary, secondary = map(cohort, (args.train, args.primary, args.secondary))
    seen = set()
    for cohort_entries, count in ((train_entries, 48), (primary, 16), (secondary, 16)):
        family = {entry["family"] for entry in cohort_entries}
        if len(cohort_entries) != count or seen & family:
            raise ValueError("Fitting and holdout families must be disjoint")
        seen.update(family)
    paths = {role: args.features / role for role in ("train", "primary", "secondary")}
    feature_rows, feature_hashes = {}, {}
    for role, entries in (("train", train_entries), ("primary", primary), ("secondary", secondary)):
        feature_rows[role], feature_hashes[role] = feature_receipt(paths[role], entries, hashes[role])
    fit, primary_archive, primary_fields = read_frozen_calibration(args.calibration)
    secondary_archive, secondary_fields = secondary_receipts(args.secondary_cache, args.secondary_control, secondary)
    train_fields = load_training_cache(args, train_entries)
    baseline = torch.load(args.baseline, map_location="cpu", weights_only=True)
    camera, saved = load_reader(args.challenger)
    common_checkpoint_settings(baseline, saved, TRAIN_SHA256)
    model = NativeReader(len(saved["materials"])).eval()
    model.load_state_dict(baseline["weights"])
    rays = patch_rays(saved["size"], np.asarray(saved["intrinsic"]))
    grid = sampling_grid(saved["size"])
    args.out.mkdir(parents=True, exist_ok=False)
    projections = fit_projections(args.root, train_entries, paths["train"], feature_rows["train"],
                                  model, camera, saved, rays, grid)

    def source(role, read_depth):
        return lambda entry: prepare(args, entry, role, read_depth, feature_rows[role], model, camera,
                                     saved, rays, grid, fit, projections)

    def read_train_depth(rgb, entry):
        row = train_fields[entry["id"]]
        check_hash(rgb, row["rgb_sha256"])
        return load_depth(args.train_cache / f"{entry['id']}.npz", row["depth_sha256"])

    samples, support = prepare_training(args, train_entries, source("train", read_train_depth))
    print(f"Prepared {len(samples)} fitting frames with {sum(row['owners'] for row in support)} owners", flush=True)
    heads, initial_sha, curve = train(samples, support, args.epochs, args.seed, args.shuffle_seed)
    weights = args.out / "heads.pt"
    torch.save(dict(heads={arm: head.state_dict() for arm, head in heads.items()}, projections=projections), weights)
    del samples
    primary_source = source("primary", lambda rgb, entry: read_development_depth(
        args.primary_cache, entry, rgb, primary_fields[entry["id"]]))
    primary_rows = evaluate(args, primary, "train", primary_source, primary_archive, saved, heads)
    secondary_source = source("secondary", lambda rgb, entry: secondary_depth(
        args.secondary_cache, entry, rgb, secondary_fields[entry["id"]]))
    secondary_rows = evaluate(args, secondary, "validation", secondary_source, secondary_archive, saved, heads)
    receipt = dict(
        artifact_sha256={**hashes, "train_depth_cache": TRAIN_CACHE_SHA256, "depth_encoder": V1_MODEL_SHA256,
                         "feature_receipts": feature_hashes, "head_checkpoint": digest(weights)},
        code_sha256={name: digest(Path(function.__code__.co_filename)) for name, function in (
            ("probe", run), ("decoder", build_from_centers), ("source_fields", predicted_fields),
            ("depth_features", depth_features), ("scoring", fixed_score), ("dataset", frame))},
        config=dict(epochs=args.epochs, updates_per_head=args.epochs * len(train_entries), seed=args.seed,
                    shuffle_seed=args.shuffle_seed, adam_learning_rate=LEARNING_RATE,
                    smooth_l1_beta_blocks=SMOOTH_L1_BETA_BLOCKS, minimum_depth_blocks=MIN_DEPTH_BLOCKS,
                    hidden_width=HIDDEN_WIDTH, pca_width=PCA_WIDTH, pca_sample_grid=PCA_SAMPLE_GRID,
                    feature_layer=ENCODER_FEATURE, native_layer="head[1] 32-channel ReLU",
                    extra_channels="centered PCA with unit training sample variance, held fixed across folds",
                    shared_channels="lateral XYZ, center ray, confidence, view forward and affine scalar depth",
                    objective="owner-balanced Smooth L1 metric center depth over common photographed patches",
                    base_depth=AFFINE, initial_weights_sha256=initial_sha, zero_initial_residual=True,
                    alignment="equal output ranks by vote support, material confidence and XYZ; affine-shift "
                              "modes reuse the unfiltered affine integer translation"),
        fitting_frames=support, curve=curve, primary=primary_rows, secondary=secondary_rows,
        torch=str(torch.__version__), numpy=np.__version__, torch_cpu_threads=torch.get_num_threads(),
        elapsed_seconds=perf_counter() - start,
    )
    with (args.out / "scores.json").open("x", encoding="utf-8") as file:
        json.dump(receipt, file, indent=2, allow_nan=False)
        file.write("\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "train", "primary", "secondary", "features", "baseline", "challenger", "calibration",
                 "train-cache", "primary-cache", "secondary-cache", "secondary-control", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--shuffle-seed", type=int, default=17)
    args = parser.parse_args()
    if args.epochs < 1 or args.out.exists():
        parser.error("Use positive epochs and a fresh private output directory")
    run(args)


if __name__ == "__main__":
    main()
