"""Fit matched RGB-control and cached-V1 residual depth heads on the frozen 48-view cohort."""

import argparse
from copy import deepcopy
from hashlib import sha256
from inspect import unwrap
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import torch.nn.functional as F

from evaluation.calibrated_depth_pilot import (BASELINE_SHA256, CAMERA_SHA256, TRAIN_CACHE_SHA256,
                                               V1_MODEL_SHA256, check_hash, load_depth,
                                               load_training_cache, predicted_fields, read_camera,
                                               reference_groups)
from evaluation.calibrated_depth_support import CALIBRATION_SHA256
from evaluation.camera_relative_pilot import TRAIN_SHA256, cohort, common_checkpoint_settings
from training.dataset import digest, frame
from unrenderer.camera_relative import load_reader, patch_rays
from unrenderer.depth_prior import (DEPTH_SCALE_BLOCKS, FEATURE_NAMES, HEAD_VERSION, HIDDEN_WIDTH,
                                   MIN_DEPTH_BLOCKS, MODES, DepthResidual, corrected_depth,
                                   depth_features, head_input)
from unrenderer.native import NativeReader, native_rgb


LEARNING_RATE = 0.003
SMOOTH_L1_BETA_BLOCKS = 1.0


def setup(args):
    paths = {name: check_hash(getattr(args, name), expected) for name, expected in (
        ("snapshot", TRAIN_SHA256), ("baseline", BASELINE_SHA256), ("challenger", CAMERA_SHA256),
        ("calibration", CALIBRATION_SHA256))}
    calibration_receipt = json.loads(args.calibration.read_text(encoding="utf-8"))
    if calibration_receipt["artifact_sha256"]["train"] != TRAIN_SHA256:
        raise ValueError("V1 calibration must be from the same frozen training cohort")
    calibration = {key: calibration_receipt["fit"][key] for key in ("global_affine", "clip_depth_blocks")}
    baseline = torch.load(args.baseline, weights_only=True, map_location="cpu")
    reader, saved = load_reader(args.challenger)
    common_checkpoint_settings(baseline, saved, TRAIN_SHA256)
    model = NativeReader(len(baseline["materials"])).eval()
    model.load_state_dict(baseline["weights"])
    artifact_sha256 = {**paths, "train_cache": TRAIN_CACHE_SHA256, "v1_depth_model": V1_MODEL_SHA256}
    metadata = dict(version=HEAD_VERSION, kind="depth_prior_residual", feature_names=list(FEATURE_NAMES),
                    hidden_width=HIDDEN_WIDTH, size=saved["size"], depth_offset=saved["depth_offset"],
                    calibration=calibration, artifact_sha256=artifact_sha256,
                    modes=dict(rgb_control="extra channel zero", rgb_v1_prior="train-calibrated V1 depth"))
    return model, reader, saved, metadata


def prepare_samples(args, entries, frozen, reader, saved, metadata, cache):
    intrinsic = np.asarray(saved["intrinsic"])
    rays = patch_rays(saved["size"], intrinsic)
    samples, rows = [], []
    for entry in entries:
        name = entry["id"]
        rgb = args.root / "frames" / name / "rgb.png"
        field = cache[name]
        check_hash(rgb, field["rgb_sha256"])
        raw = load_depth(args.train_cache / f"{name}.npz", field["depth_sha256"])
        with torch.inference_mode():
            _, confidence, votes, depth, valid, ray, rotation = predicted_fields(rgb, frozen, reader, saved, rays)
        features = depth_features(native_rgb(rgb), votes, ray, confidence, rotation, raw, metadata)

        # The cached RGB feature tensor is complete before opening any training labels.
        _, owners, visible = frame(args.root, entry, "train")
        target, groups = reference_groups(owners, visible, read_camera(rgb), valid)
        indices = np.concatenate(groups)
        counts = np.array([len(group) for group in groups])
        depth_target = torch.from_numpy(np.repeat(target, counts).astype(np.float32))
        weights = torch.from_numpy(np.repeat(1 / counts, counts).astype(np.float32))
        samples.append((features.flatten(0, 1)[indices], torch.from_numpy(depth.ravel()[indices].astype(np.float32)),
                        depth_target, weights))
        rows.append(dict(id=name, family=entry["family"], frame_sha256=entry["frame_sha256"],
                         rgb_sha256=field["rgb_sha256"], depth_sha256=field["depth_sha256"],
                         owners=len(groups), supervised_patches=len(indices)))
    return samples, rows


def train_heads(samples, rows, epochs, seed, shuffle_seed):
    torch.manual_seed(seed)
    initial = DepthResidual()
    initial_hash = sha256(b"".join(tensor.detach().numpy().tobytes()
                                   for tensor in initial.state_dict().values())).hexdigest()
    heads = {mode: deepcopy(initial) for mode in MODES}
    optimizers = {mode: torch.optim.Adam(head.parameters(), lr=LEARNING_RATE) for mode, head in heads.items()}
    order = torch.Generator().manual_seed(shuffle_seed)
    average_owner_count = sum(row["owners"] for row in rows) / len(rows)
    curve = []
    for epoch in range(1, epochs + 1):
        sums = dict.fromkeys(MODES, 0.0)
        for index in torch.randperm(len(samples), generator=order).tolist():
            features, original, target, weights = samples[index]
            for mode, head in heads.items():
                optimizer = optimizers[mode]
                prediction = corrected_depth(head, head_input(features, mode), original)
                patch_error = F.smooth_l1_loss(prediction, target, beta=SMOOTH_L1_BETA_BLOCKS, reduction="none")
                loss = (weights * patch_error).sum() / average_owner_count
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                sums[mode] += float(loss.detach())
        epoch_losses = {mode: value / len(samples) for mode, value in sums.items()}
        curve.append(dict(epoch=epoch, owner_weighted_smooth_l1_blocks=epoch_losses))
        if epoch == 1 or epoch == epochs or epoch % 5 == 0:
            print(json.dumps(curve[-1]), flush=True)
    return heads, initial_hash, curve


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "snapshot", "baseline", "challenger", "train-cache", "calibration", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--shuffle-seed", type=int, default=17)
    args = parser.parse_args()
    receipt = args.out.with_suffix(".receipt.json")
    if args.epochs < 1 or args.out.exists() or receipt.exists():
        parser.error("Use positive epochs and fresh output paths")

    start = perf_counter()
    torch.set_num_threads(1)
    model, reader, saved, metadata = setup(args)
    entries = cohort(args.snapshot)
    if len(entries) != 48:
        raise ValueError("Expected 48 pinned fitting frames")
    cache = load_training_cache(args, entries)
    samples, rows = prepare_samples(args, entries, model, reader, saved, metadata, cache)
    print(f"Prepared {len(samples)} RGB feature grids with {sum(row['owners'] for row in rows)} owners", flush=True)
    heads, initial_hash, curve = train_heads(samples, rows, args.epochs, args.seed, args.shuffle_seed)

    checkpoint = dict(**metadata, seed=args.seed, shuffle_seed=args.shuffle_seed, epochs=args.epochs,
                      updates_per_arm=args.epochs * len(samples), initial_weights_sha256=initial_hash,
                      weights={mode: head.state_dict() for mode, head in heads.items()})
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("xb") as file:
        torch.save(checkpoint, file)
    report = {key: value for key, value in checkpoint.items() if key != "weights"}
    report.update(checkpoint_sha256=digest(args.out), frames=rows, curve=curve,
                  objective="Smooth L1 metric forward-center depth. Average loss per owner over its valid "
                            "baseline-foreground reference patches. Each photographed owner contributes equal "
                            "weight across the fitting cohort. Both arms share frame order and Adam updates.",
                  optimization=dict(adam_learning_rate=LEARNING_RATE, smooth_l1_beta_blocks=SMOOTH_L1_BETA_BLOCKS,
                                    minimum_predicted_depth_blocks=MIN_DEPTH_BLOCKS,
                                    feature_depth_scale_blocks=DEPTH_SCALE_BLOCKS),
                  code_sha256={name: digest(Path(unwrap(operation).__code__.co_filename)) for name, operation in {
                      "trainer": train_heads, "head": depth_features, "source_inputs": predicted_fields,
                      "dataset": frame, "frozen_camera_reader": load_reader}.items()},
                  torch=str(torch.__version__), torch_cpu_threads=torch.get_num_threads(),
                  elapsed_seconds=perf_counter() - start)
    with receipt.open("x", encoding="utf-8") as file:
        json.dump(report, file, indent=2, allow_nan=False)
        file.write("\n")


if __name__ == "__main__":
    main()
