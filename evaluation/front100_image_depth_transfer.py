"""Replay the frozen image-offset calibrator once on the nonsealed Front 100 ruler panel."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from evaluation import front100_pretrained_transfer as transfer
from evaluation.cache_front100_depth_encoder import ARCHIVED_CACHE_SHA256, SNAPSHOT_SHA256
from evaluation.calibrated_depth_pilot import invert, medians, reference_groups, score_build
from evaluation.camera_relative_pilot import TRAIN_SHA256, cohort
from evaluation.depth_prior_pilot import budget_filters, fixed_score, report_depth, report_placement
from evaluation.front100_ruler_scale_oracle import POSE_RECEIPT_SHA256, nearby_depth_pairs
from evaluation.frozen_depth_feature_probe import feature_map
from evaluation.image_depth_calibration import (
    CONSTANT, FEATURES, GLOBAL, RIDGE, checked_shift, load_frozen, source_features, source_frame, source_offset,
)
from evaluation.material_swap import fingerprint
from evaluation.pretrained_lattice_phase import located_sets
from evaluation.v1_hybrid_pilot import winner_support
from training.dataset import digest
from unrenderer.camera_relative import build_from_centers


ARMS = (GLOBAL, CONSTANT, RIDGE)


def read_features(args, entries, original):
    path = args.encoder_cache / "receipt.json"
    receipt = transfer.read(path)
    expected = (SNAPSHOT_SHA256, ARCHIVED_CACHE_SHA256, original["artifacts_sha256"]["features"]["train"])
    if (receipt["snapshot_sha256"], receipt["archived_cache_sha256"],
            receipt["frozen_probe_feature_receipt_sha256"]) != expected:
        raise ValueError("Transfer feature preprocessing differs from the frozen fitting run")
    rows = transfer.unique_rows(receipt["frames"])
    if rows.keys() != {entry["id"] for entry in entries}:
        raise ValueError("Transfer encoder cache must cover the exact panel")
    return rows, digest(path)


def stage(entry, fixture, args, fields, token_fields, history, frozen, fit):
    model, reader, saved, rays, calibration = frozen
    name = entry["id"]
    image, normals, raw = transfer.load_source(fixture, args.archived_cache, entry, fields[name])
    if token_fields[name]["archived_field_sha256"] != fields[name]["field_sha256"]:
        raise ValueError(f"Encoder fields do not certify the frozen scalar depth: {name}")
    encoder = feature_map(args.encoder_cache, token_fields[name], image)
    maps, affine, features = source_frame(image, raw, encoder, model, reader, saved, rays, calibration)
    ids, confidence, _, _, valid, ray, rotation = maps
    requested = {GLOBAL: 0.0, CONSTANT: fit["intercept_blocks"], RIDGE: source_offset(features, fit)}
    offsets = {arm: checked_shift(affine, valid, value, fit["bounds_blocks"]) for arm, value in requested.items()}
    depths, builds, support = {}, {}, {}
    for arm, offset in offsets.items():
        depth = affine.copy()
        depth[valid] += offset
        centers = invert(ray, depth, rotation)
        if not np.array_equal(valid, (ids > 0) & np.isfinite(confidence) & np.isfinite(centers).all(-1)):
            raise ValueError(f"Image-wide depth correction changed valid foreground on {name}")
        build = build_from_centers(centers, ids, confidence, saved["materials"])
        depths[arm], builds[arm] = depth, build
        support[arm] = winner_support(build, centers, ids, confidence)

    archived_builds, _, _, rgb_rotation, _, legacy_choice = transfer.source_outputs(
        image, normals, raw, model, reader, saved, calibration)
    legacy = archived_builds["depth_and_normals"]
    if fingerprint(legacy) != history[name]["build_sha256"]["legacy_affine"] or legacy_choice != history[name]["legacy_pose"]:
        raise ValueError(f"Archived legacy-normal affine build did not replay: {name}")
    if not np.array_equal(rgb_rotation, rotation) or builds[GLOBAL] != archived_builds["depth_only"]:
        raise ValueError(f"Published raw RGB-pose depth source recipe did not replay: {name}")
    budget, filtered, _ = budget_filters(builds, support)
    limited = {arm: choice["equal_output_count"] for arm, choice in filtered.items()}
    print(f"Sources frozen for {name}: archived legacy hash and raw RGB recipe reproduced", flush=True)
    return dict(entry=entry, legacy=legacy, depths=depths, valid=valid, builds=builds, limited=limited,
                receipt=dict(**entry, source_foreground=int(valid.sum()),
                    rgb_sha256=fields[name]["rgb_sha256"], feature_sha256=token_fields[name]["feature_sha256"],
                    scalar_features=features[0].tolist(), requested_offsets_blocks=requested,
                    applied_offsets_blocks=offsets, equal_output_count=budget, legacy_affine_sha256=fingerprint(legacy),
                    build_sha256={arm: fingerprint(build) for arm, build in builds.items()}))


def score(staged, fixture, release, archived, saved):
    intrinsic = np.asarray(saved["intrinsic"])
    vocabulary = set(saved["materials"])
    depth_rows, positions = defaultdict(list), defaultdict(list)
    frames = []
    for case in staged:
        entry = case["entry"]
        name = entry["id"]
        folder = fixture / name
        owners, visible, truth, _, _ = transfer.load_reference(folder, entry, release[name], intrinsic)
        camera = transfer.read(folder / "labels.json")["camera"]
        legacy_score = score_build(entry, case["legacy"], owners, visible)
        legacy_locations = located_sets(case["legacy"], owners, visible, truth, legacy_score["registration"])
        legacy_stats = transfer.covered_counts(legacy_score, legacy_locations, truth, vocabulary)
        if dict(legacy_stats, registration=list(legacy_stats["registration"])) != archived[name]["scores"]["ordinary"]["legacy_affine"]:
            raise ValueError(f"Archived legacy-normal affine ordinary scores did not replay: {name}")

        target, groups = reference_groups(owners, visible, camera, case["valid"])
        close, far = nearby_depth_pairs(target)
        ordinary = {arm: score_build(entry, build, owners, visible) for arm, build in case["builds"].items()}
        shared_shift = ordinary[GLOBAL]["registration"]
        for arm, build in case["builds"].items():
            row = ordinary[arm]
            limited = case["limited"][arm]
            positions[arm, "ordinary"].append(row)
            for mode, option, translation in (("equal_output", limited, row["registration"]),
                                               ("affine_shift", build, shared_shift),
                                               ("equal_output_affine_shift", limited, shared_shift)):
                positions[arm, mode].append(fixed_score(entry, option, owners, visible, truth, translation))
            estimate = medians(case["depths"][arm], groups)
            order = estimate[far] - estimate[close]
            near = dict(pairs=len(order), correct=int((order > 0).sum()), tied=int((order == 0).sum()))
            depth_rows[arm].append((entry, estimate - target, near))
        frames.append(dict(**case["receipt"], reference_owners=len(truth), common_depth_owners=len(groups),
                           historic_legacy_scores_reproduced=True))
        print(f"Scored {name}: archived ordinary legacy scores reproduced", flush=True)
    if any(not all(row[2] == base[2] for row, base in zip(depth_rows[arm], depth_rows[GLOBAL], strict=True))
           for arm in (CONSTANT, RIDGE)):
        raise ValueError("Expected the original nearby depth order on every frame")
    return dict(frames=frames, arms={arm: dict(
        owner_depth=report_depth(depth_rows[arm]),
        builds={mode: report_placement(rows) for (candidate, mode), rows in positions.items() if candidate == arm},
    ) for arm in ARMS})


@torch.inference_mode()
def run(args):
    start = perf_counter()
    torch.set_num_threads(1)
    transfer.check_hash(args.snapshot, SNAPSHOT_SHA256)
    transfer.check_hash(args.train, TRAIN_SHA256)
    transfer.check_hash(args.pose_receipt, POSE_RECEIPT_SHA256)
    transfer.check_hash(args.archived_cache / "receipt.json", ARCHIVED_CACHE_SHA256)
    original = transfer.read(args.fitting_receipt)
    if original["artifacts_sha256"]["train"] != TRAIN_SHA256:
        raise ValueError("Checkpoint fitting receipt must use the frozen camera-relative training images")
    transfer.check_hash(args.checkpoint, original["artifacts_sha256"]["offset_model"])
    fit = transfer.read(args.checkpoint)["fit"]
    if tuple(fit["feature_names"]) != FEATURES:
        raise ValueError("Transfer expects the unmodified fitted feature schema")
    fixture = args.fixture_root / "frames" / transfer.DATASET
    entries, release = transfer.read_snapshot(fixture, args.snapshot)
    train_families = {entry["family"] for entry in cohort(args.train)}
    test_families = {entry["family"] for entry in entries}
    if train_families & test_families:
        raise ValueError("The transferred model must not use any fitting family on the scored panel")
    cached = transfer.read(args.archived_cache / "receipt.json")
    transfer.require_cache_provenance(cached, args.snapshot)
    history = transfer.unique_rows(transfer.read(args.pose_receipt)["frames"])
    fields = transfer.unique_rows(cached["frames"])
    tokens, token_receipt_sha = read_features(args, entries, original)
    model, reader, saved, rays, calibration, _, _ = load_frozen(args.camera_run)
    frozen = model, reader, saved, rays, calibration

    # Keep all source builds fixed before opening any reference labels in this panel.
    staged = [stage(entry, fixture, args, fields, tokens, history, frozen, fit) for entry in entries]
    staged_seconds = perf_counter() - start
    print(f"Frozen {len(staged)} complete sets of source builds before opening labels", flush=True)
    result = score(staged, fixture, release, history, saved)
    receipt = dict(
        scope="One-shot transfer of the unchanged offset checkpoint to the nonsealed Front 100 ruler panel. "
              "The panel has distinct fitting-family IDs and prior exposure in unrelated ruler and pose research.",
        scoring="All three experiment arms use the original V4 RGB pose. The separate archived verification "
                "uses legacy-normal affine and compares every build hash and ordinary score. At equal output, "
                "the support-ranked prefix uses the minimum natural count among the three experiment arms.",
        fitting_families=sorted(train_families), scoring_families=sorted(test_families), optimization_updates=0,
        artifacts_sha256=dict(checkpoint=digest(args.checkpoint), fitting_receipt=digest(args.fitting_receipt),
                              train=TRAIN_SHA256, snapshot=SNAPSHOT_SHA256, historical_pose=POSE_RECEIPT_SHA256,
                              archived_cache=ARCHIVED_CACHE_SHA256, encoder_cache=token_receipt_sha),
        code_sha256=dict(transfer=digest(Path(__file__)),
                         fit=digest(Path(source_features.__code__.co_filename)),
                         frozen_recipe=digest(Path(transfer.source_outputs.__code__.co_filename))),
        **result, source_seconds=staged_seconds, elapsed_seconds=perf_counter() - start,
        torch=str(torch.__version__), cpu_threads=torch.get_num_threads(),
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as handle:
        json.dump(receipt, handle, indent=2, allow_nan=False)
        handle.write("\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("fixture-root", "snapshot", "train", "fitting-receipt", "checkpoint", "camera-run",
                 "archived-cache", "encoder-cache", "pose-receipt", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Use a fresh transfer receipt path")
    run(args)


if __name__ == "__main__":
    main()
