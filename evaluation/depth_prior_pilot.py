"""Score matched RGB depth heads with and without the frozen V1 inverse-depth prior."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from inspect import unwrap
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import __version__ as pillow_version
import torch

from evaluation.calibrated_depth_pilot import (
    BASELINE_SHA256, CAMERA_SHA256, TRAIN_CACHE_SHA256, V1_MODEL_SHA256, check_hash, invert,
    load_depth, medians, predicted_fields, read_camera, reference_groups, score_build, substitute_depth,
)
from evaluation.calibrated_depth_support import (
    CALIBRATION_SHA256, NEAR_DEPTH_GAP, read_development_depth, read_frozen_calibration,
)
from evaluation.camera_relative_pilot import (
    DEVELOPMENT_SHA256, TRAIN_SHA256, cohort, common_checkpoint_settings,
)
from evaluation.material_swap import fingerprint
from evaluation.secondary_depth_check import SECONDARY_SHA256
from evaluation.training_report import summarize, trace
from evaluation.v1_hybrid_pilot import winner_support
from training.dataset import digest, frame
from unrenderer.camera_relative import build_from_centers, load_reader, patch_rays, world_centers
from unrenderer.native import NativeReader, native_rgb


CONTROLS = ("learned_depth", "v1_global_affine")
HEADS = ("rgb_control", "rgb_v1_prior")
ARMS = (*CONTROLS, *HEADS)
THRESHOLDS = (4, 8)
SECONDARY_RECEIPT_SHA256 = "d60ff779932622c8d1e1c0ec364e1ff22e8131795541d842bde28d728e34da8a"
SECONDARY_CACHE_SHA256 = "e7ee957913780ca70e582d6668d1f6d1e186ee0a9fc635368b73ea954d5461a9"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def verify_heads(saved, fit):
    hashes = dict(snapshot=TRAIN_SHA256, baseline=BASELINE_SHA256, challenger=CAMERA_SHA256,
                  train_cache=TRAIN_CACHE_SHA256, calibration=CALIBRATION_SHA256, v1_depth_model=V1_MODEL_SHA256)
    if any(saved["artifact_sha256"].get(key) != value for key, value in hashes.items()):
        raise ValueError("Depth heads do not use the same frozen training and predictor inputs")
    if saved["calibration"] != {key: fit[key] for key in ("global_affine", "clip_depth_blocks")}:
        raise ValueError("Depth head prior differs from the frozen V1 global affine calibration")


def secondary_receipts(cache, receipt_path, entries):
    cache_path = cache / "receipt.json"
    check_hash(cache_path, SECONDARY_CACHE_SHA256)
    check_hash(receipt_path, SECONDARY_RECEIPT_SHA256)
    frozen, receipt = read(cache_path), read(receipt_path)
    if (frozen["snapshot_sha256"], frozen["model_sha256"], receipt["secondary_sha256"],
            receipt["calibration_sha256"], receipt["cache_sha256"]) != (
            SECONDARY_SHA256, V1_MODEL_SHA256, SECONDARY_SHA256, CALIBRATION_SHA256, SECONDARY_CACHE_SHA256):
        raise ValueError("Secondary archive did not use the pinned fold, depth model and calibration")
    fields = {row["id"]: row for row in frozen["frames"]}
    archived = {arm: {row["id"]: row for row in receipt["arms"][arm]["frames"]} for arm in CONTROLS}
    expected = {entry["id"] for entry in entries}
    if fields.keys() != expected or any(rows.keys() != expected for rows in archived.values()):
        raise ValueError("Secondary archive is missing a frozen frame")
    return archived, fields


def secondary_depth(cache, entry, rgb, field):
    check_hash(rgb, field["rgb_sha256"])
    return load_depth(cache / (entry["id"] + ".npz"), field["depth_sha256"])


def budget_filters(builds, support):
    budget = min(len(build["blocks"]) for build in builds.values())
    filtered, ranked_blocks = {}, {}
    for arm, build in builds.items():
        counts = support[arm]
        blocks = build["blocks"]
        ranked = sorted(blocks, key=lambda block: (-counts[block["xyz"]], -block["material_score"], block["xyz"]))
        ranked_blocks[arm] = ranked
        filtered[arm] = {"equal_output_count": dict(build, blocks=ranked[:budget])}
        for threshold in THRESHOLDS:
            filtered[arm][f"min_support_{threshold}"] = dict(
                build, blocks=[block for block in blocks if counts[block["xyz"]] >= threshold])
    return budget, filtered, ranked_blocks


def extras_capped_build(build, ranked, truth, registration, budget):
    """Keep the source-ranked prefix before admitting the first excess false placement."""
    extras = 0
    for index, block in enumerate(ranked):
        registered = tuple(a + b for a, b in zip(block["xyz"], registration, strict=True))
        extras += registered not in truth
        if extras > budget:
            return dict(build, blocks=ranked[:index])
    return build


def fixed_score(entry, build, owners, visible, truth, registration):
    traced = trace(build, owners, visible, registration)
    positions = traced.keys() & truth.keys()
    typed = {point for point in positions if traced[point][1] == truth[point]}
    own = {point for point in positions if traced[point][0]}
    denominator = len(truth) + len(traced)
    return dict(id=entry["id"], family=entry["family"], registration=registration,
                correct=len(positions), correct_id=len(typed), own=len(own), own_id=len(own & typed),
                extras=len(traced) - len(positions), missing=len(truth) - len(positions),
                position_id_f1=2 * len(typed) / denominator if denominator else 1)


def signed_errors(values):
    return dict(owner_count=len(values), within_half_block=int((np.abs(values) <= .5).sum()),
                median_absolute_error_blocks=float(np.median(np.abs(values))),
                median_bias_blocks=float(np.median(values)))


def depth_rows(depths, valid, owners, visible, camera):
    target, groups = reference_groups(owners, visible, camera, valid)
    left, right = np.triu_indices(len(target), 1)
    gaps = target[left] - target[right]
    near = (np.abs(gaps) >= NEAR_DEPTH_GAP[0]) & (np.abs(gaps) <= NEAR_DEPTH_GAP[1])
    left, right, gaps = left[near], right[near], gaps[near]
    results = {}
    for arm, metric_depth in depths.items():
        predicted = medians(metric_depth, groups)
        errors = predicted - target
        order = predicted[left] - predicted[right]
        rows = dict(pairs=len(order), correct=int((order * gaps > 0).sum()), tied=int((order == 0).sum()))
        results[arm] = (errors, rows)
    return results, sum(len(group) for group in groups)


def report_placement(rows):
    families = sorted({row["family"] for row in rows})
    return dict(**summarize(rows), frames=rows, families={
        family: summarize([row for row in rows if row["family"] == family]) for family in families})


def report_depth(rows):
    def rollup(items):
        errors = signed_errors(np.concatenate([values for _, values, _ in items]))
        pairs = Counter()
        for _, _, order in items:
            pairs.update(order)
        return dict(**errors, near_depth_pair_order=dict(**pairs, accuracy=pairs["correct"] / pairs["pairs"]
                                                         if pairs["pairs"] else None))

    families = sorted({entry["family"] for entry, _, _ in rows})
    frames = [dict(id=entry["id"], family=entry["family"], **signed_errors(errors), near_depth_pair_order=order)
              for entry, errors, order in rows]
    return dict(**rollup(rows), frames=frames, families={family: rollup([row for row in rows
                                                      if row[0]["family"] == family]) for family in families})


def review_fold(args, entries, split, field_rows, archived, read_field, model, reader, saved,
                depth_heads, head_settings, fit, depth_features, predict_head_depths):
    intrinsic = np.asarray(saved["intrinsic"])
    rays = patch_rays(saved["size"], intrinsic)
    placement = defaultdict(list)
    owner_depth = defaultdict(list)
    receipts = []
    for entry in entries:
        name = entry["id"]
        rgb = args.root / "frames" / name / "rgb.png"
        field = field_rows[name]
        raw = read_field(entry, rgb, field)
        ids, confidence, votes, base_depth, valid, ray, rotation = predicted_fields(rgb, model, reader, saved, rays)
        prior, _ = substitute_depth(raw, base_depth, valid, fit)
        features = depth_features(native_rgb(rgb), votes, ray, confidence, rotation, raw, head_settings)
        learned = predict_head_depths(depth_heads, features, base_depth, valid)
        if learned.keys() != set(HEADS):
            raise ValueError("Expected a matched RGB control and RGB plus V1 prior")
        depths = {**{arm: prior[arm] for arm in CONTROLS}, **learned}
        builds, support = {}, {}
        for arm, depth in depths.items():
            if (depth.shape != base_depth.shape or not (np.isfinite(depth[valid]) & (depth[valid] > 0)).all()
                    or not np.array_equal(depth[~valid], base_depth[~valid], equal_nan=True)):
                raise ValueError(f"{arm} changed the valid patch support on {name}")
            centers = (world_centers(votes, intrinsic, rotation) if arm == "learned_depth"
                       else invert(ray, depth, rotation))
            if not np.array_equal((ids > 0) & np.isfinite(confidence) & np.isfinite(centers).all(-1), valid):
                raise ValueError(f"{arm} changed foreground geometry support on {name}")
            builds[arm] = build_from_centers(centers, ids, confidence, saved["materials"])
            support[arm] = winner_support(builds[arm], centers, ids, confidence)
        budget, filtered, ranked = budget_filters(builds, support)
        geometry_hashes = {arm: fingerprint(build) for arm, build in builds.items()}

        # All depth fields, decoded winners, and source budget choices are now fixed.
        _, owners, visible = frame(args.root, entry, split)
        truth = {tuple(block["xyz_world"]): block["block_id"] for block in visible.values()}
        diagnostics, owner_patches = depth_rows(depths, valid, owners, visible, read_camera(rgb))
        original_rows = {arm: score_build(entry, build, owners, visible) for arm, build in builds.items()}
        extras_budget = min(row["extras"] for row in original_rows.values())
        for arm, build in builds.items():
            row = original_rows[arm]
            if arm in CONTROLS and dict(row, registration=list(row["registration"])) != archived[arm][name]:
                raise ValueError(f"Frozen unfiltered control did not replay: {arm} on {name}")
            placement[arm, "unfiltered"].append(row)
            for mode, limited in filtered[arm].items():
                placement[arm, mode].append(fixed_score(entry, limited, owners, visible, truth, row["registration"]))
            capped = extras_capped_build(build, ranked[arm], truth, row["registration"], extras_budget)
            matched = fixed_score(entry, capped, owners, visible, truth, row["registration"])
            if matched["extras"] != extras_budget:
                raise ValueError(f"Reference-budget prefix did not match the extras budget: {arm} on {name}")
            placement[arm, "equal_extras_reference_budget"].append(matched)
            owner_depth[arm].append((entry, *diagnostics[arm]))
        receipts.append(dict(id=name, family=entry["family"], frame_sha256=entry["frame_sha256"],
                             depth_sha256=field["depth_sha256"], valid_patches=int(valid.sum()),
                             valid_patch_mask_sha256=sha256(valid.tobytes()).hexdigest(),
                             valid_photographed_patches=owner_patches, equal_output_count=budget,
                             equal_extras_reference_budget=extras_budget,
                             unfiltered_build_sha256=geometry_hashes))
        print(f"{split} {name}: frozen controls matched, {len(builds)} paired arms scored", flush=True)
    return dict(producer_split=split, frames=receipts,
                arms={arm: dict(owner_depth=report_depth(owner_depth[arm]), builds={mode: report_placement(rows)
                           for (candidate, mode), rows in placement.items() if arm == candidate}) for arm in ARMS})


@torch.inference_mode()
def analyze(args):
    from unrenderer.depth_prior import depth_features, load_depth_heads, predict_head_depths

    start = perf_counter()
    torch.set_num_threads(1)
    hashes = {name: check_hash(getattr(args, name), expected) for name, expected in (
        ("train", TRAIN_SHA256), ("primary", DEVELOPMENT_SHA256), ("secondary", SECONDARY_SHA256),
        ("baseline", BASELINE_SHA256), ("challenger", CAMERA_SHA256))}
    train, primary, secondary = map(cohort, (args.train, args.primary, args.secondary))
    seen_families = set()
    for entries, expected in ((train, 48), (primary, 16), (secondary, 16)):
        families = {entry["family"] for entry in entries}
        if len(entries) != expected or seen_families & families:
            raise ValueError("Both frozen development folds must stay disjoint from each other and fitting")
        seen_families.update(families)
    fit, primary_archive, primary_fields = read_frozen_calibration(args.calibration)
    secondary_archive, secondary_fields = secondary_receipts(args.secondary_cache, args.secondary_control, secondary)

    baseline = torch.load(args.baseline, weights_only=True, map_location="cpu")
    reader, saved = load_reader(args.challenger)
    common_checkpoint_settings(baseline, saved, TRAIN_SHA256)
    model = NativeReader(len(baseline["materials"])).eval()
    model.load_state_dict(baseline["weights"])
    depth_heads, head_settings = load_depth_heads(args.head_checkpoint)
    verify_heads(head_settings, fit)
    if head_settings["depth_offset"] != saved["depth_offset"]:
        raise ValueError("Depth head feature offset disagrees with the frozen camera predictor")

    def score_fold(entries, split, fields, archived, reader_fn):
        return review_fold(args, entries, split, fields, archived, reader_fn, model, reader, saved,
                           depth_heads, head_settings, fit, depth_features, predict_head_depths)

    primary_result = score_fold(primary, "train", primary_fields, primary_archive,
                                  lambda entry, rgb, field: read_development_depth(args.primary_cache, entry, rgb, field))
    secondary_result = score_fold(secondary, "validation", secondary_fields, secondary_archive,
                                    lambda entry, rgb, field: secondary_depth(args.secondary_cache, entry, rgb, field))
    code = {name: digest(Path(unwrap(operation).__code__.co_filename)) for name, operation in {
        "evaluator": analyze, "depth_head": predict_head_depths, "depth_features": depth_features,
        "decoder": build_from_centers, "frozen_fields": predicted_fields, "ownership": trace,
        "controls": score_build, "dataset": frame}.items()}
    return dict(
        scope="No-fit held-out evaluation of matched RGB heads with separate V1-prior input ablation.",
        artifact_sha256=dict(**hashes, calibration=CALIBRATION_SHA256, secondary_control=SECONDARY_RECEIPT_SHA256,
                             secondary_cache=SECONDARY_CACHE_SHA256, v1_depth_model=V1_MODEL_SHA256,
                             head_checkpoint=digest(args.head_checkpoint)),
        code_sha256=code,
        training={key: head_settings[key] for key in ("epochs", "seed", "shuffle_seed")},
        contracts="Only camera-forward depth changes. Baseline v2 owns foreground, confidence and block ID. "
                  "V4 supplies the same center ray and RGB-estimated orientation. All arms use the same decoder.",
        depth_metrics="One median predicted depth per photographed owner across identical valid foreground "
                      "patches. Near pairs are distinct owners in a single frame with 0.5–1.0 blocks true depth "
                      "difference. Ties are not correct. Positive bias is too far.",
        budget_diagnostics="Each arm keeps its unfiltered position-only translation when filtered. "
                           "Equal-output arms keep the smallest unfiltered output count per frame, jointly across "
                           "all source outputs. Rank by descending exact-XYZ votes, then original confidence "
                           "and coordinates. Same output budget still lets false extras differ. The separate "
                           "equal-extras reference diagnostic uses the same rank and cuts its prefix immediately "
                           "before the next false placement would exceed the fewest unfiltered extras in the frame. "
                           "This diagnostic uses truth to set the budget and cutoff.",
        vote_thresholds=THRESHOLDS, near_depth_gap=NEAR_DEPTH_GAP,
        folds=dict(primary=primary_result, secondary=secondary_result),
        elapsed_seconds=perf_counter() - start, device="cpu", torch=str(torch.__version__),
        numpy=np.__version__, pillow=pillow_version,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "train", "primary", "secondary", "baseline", "challenger", "calibration",
                 "primary-cache", "secondary-cache", "secondary-control", "head-checkpoint", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Use a fresh depth-prior evaluation receipt")
    result = analyze(args)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
