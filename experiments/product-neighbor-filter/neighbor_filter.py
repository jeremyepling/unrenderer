"""Replay the frozen 36-image build and rank its candidates using source evidence only."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from evaluation.calibrated_depth_pilot import (
    BASELINE_SHA256, CAMERA_SHA256, invert, predicted_fields, substitute_depth,
)
from evaluation.calibrated_depth_support import CALIBRATION_SHA256
from evaluation.camera_relative_pilot import TRAIN_SHA256, common_checkpoint_settings
from evaluation.front100_ruler_multiplier import MULTIPLIER, metric_multiplier
from evaluation.material_swap import fingerprint
from evaluation.native_scale_panel import DATASET, NONSEALED, PLAN_SHA256, check
from evaluation.texture_metric_scale import chart_convention, estimate_metric_scale, read
from evaluation.wide_normal_pose import choose_wide_rotation
from training.dataset import digest
from unrenderer.camera_relative import PATCH_SIZE, build_from_centers, load_reader, patch_rays
from unrenderer.native import NativeReader, native_rgb


REPO = Path(r"C:\code\minecraft\unrenderer")
PREVIOUS_RUN = REPO / "runs" / "product-camera-texture-36"
DEFAULT_OUT = REPO / "runs" / "product-neighbor-filter-36"
COHORT = REPO / "runs" / "product-panel-36" / "cohort.json"
DATASET_ROOT = Path(r"D:\MinecraftDatasets\visible-block-training-v1")
CAMERA_RUN = REPO.parent / "unrenderer-worktrees" / "camera-relative" / "runs" / "camera-pilot"
PANEL_SHA = "b4215818351ba4409f8f440ef33215f5a040a6156d3f43a022108f125a45f82e"
COHORT_SHA = "3876be2ee915c9eb4f6a4cab25261be0d8b8aaa80d6b6f2582ed2940ad3b80f5"
CACHE_SHA = "5000cca5489fc603881a89536403105fc8bbefde37f26cf569a722bc7db57bb4"
VERIFICATION_SHA = "ebc398997f1c788c9345964f467a3dc573413df64033ca2703dd2c8fb323301d"
MIN_NORMAL_COSINE = 0.86
RGB_EDGE_SCALE = 0.18
ARMS = {
    "confidence": "Best frozen winner material probability, then XYZ.",
    "support": "Count of foreground patch votes rounding to the candidate, then winner confidence and XYZ.",
    "adjacency": "log2(1 + patch votes) + 1.8 × grid-6 degree / 6, then winner confidence and XYZ.",
    "local_face": "log2(1 + patch votes) + 1.1 × strongest tangent link + 0.7 × strongest corner link, "
                  "then winner confidence and XYZ.",
}


def pinned_artifacts(prior, cohort, camera_run):
    inputs = {
        "panel": (prior / "panel.json", PANEL_SHA),
        "cohort": (cohort, COHORT_SHA),
        "chart_cache": (prior / "charts" / "receipt.json", CACHE_SHA),
        "chart_verification": (prior / "chart-verification.json", VERIFICATION_SHA),
        "material_checkpoint": (camera_run / "baseline.pt", BASELINE_SHA256),
        "camera_checkpoint": (camera_run / "camera.pt", CAMERA_SHA256),
        "affine_calibration": (camera_run / "calibrated-depth.json", CALIBRATION_SHA256),
    }
    for path, expected in inputs.values():
        check(path, expected)
    return {name: dict(path=str(path), sha256=expected) for name, (path, expected) in inputs.items()}


def frozen_entries(prior, cohort):
    panel = read(prior / "panel.json")
    cache = read(prior / "charts" / "receipt.json")
    verification = read(prior / "chart-verification.json")
    if (panel["dataset"], panel["plan_sha256"], panel["cohort_sha256"]) != (DATASET, PLAN_SHA256, COHORT_SHA):
        raise ValueError("Unexpected frozen product panel provenance")
    if not cache["complete"] or (cache["snapshot_sha256"], cache["cohort_sha256"]) != (PANEL_SHA, COHORT_SHA):
        raise ValueError("Unexpected frozen product chart cache provenance")
    if (verification["complete"], verification["frames"], verification["cache_receipt_sha256"],
            verification["snapshot_sha256"], verification["cohort_sha256"]) != (True, 36, CACHE_SHA, PANEL_SHA, COHORT_SHA):
        raise ValueError("Product chart verification did not pass")
    entries = panel["frames"]
    ids = [entry["id"] for entry in entries]
    cached = {entry["id"]: entry for entry in cache["frames"]}
    if (len(ids), len(set(ids)), len(cache["frames"])) != (36, 36, 36) or set(ids) != cached.keys():
        raise ValueError("Chart cache must cover the exact 36-image product panel")
    if ids != [entry["id"] for entry in read(cohort)["frames"]]:
        raise ValueError("Product panel order or membership differs from its original cohort")
    if any(entry["split"] not in NONSEALED or Path(entry["id"]).name != entry["id"] for entry in entries):
        raise ValueError("Only nonsealed product captures are eligible")
    return [(entry["id"], entry["files"]["rgb.png"], cached[entry["id"]]) for entry in entries]


def load_source_model(camera_run):
    baseline = torch.load(camera_run / "baseline.pt", weights_only=True, map_location="cpu")
    reader, saved = load_reader(camera_run / "camera.pt")
    common_checkpoint_settings(baseline, saved, TRAIN_SHA256)
    material = NativeReader(len(saved["materials"])).eval()
    material.load_state_dict(baseline["weights"])
    rays = patch_rays(saved["size"], np.asarray(saved["intrinsic"]))
    return material, reader, saved, rays, read(camera_run / "calibrated-depth.json")["fit"]


def replay(rgb, rgb_sha, cached, cache, frozen):
    """Replay the multiplier branch of evaluation.native_scale_score.stage with its patch fields."""
    model, reader, saved, rays, calibration = frozen
    if rgb_sha != cached["rgb_sha256"]:
        raise ValueError(f"Chart-cache RGB differs from the frozen panel for {rgb}")
    check(rgb, rgb_sha)
    field = cache / f"{cached['id']}.npz"
    check(field, cached["field_sha256"])
    with np.load(field, allow_pickle=False) as data:
        normals = data["normal"]
        raw_inverse = data["depth"].astype(np.float64)
    chart = cache / cached["id"] / "charts.json"
    check(chart, cached["charts_sha256"])
    packet = read(chart)
    chart_convention(packet, rgb_sha)

    ids, confidence, _, learned, valid, ray, rotation = predicted_fields(rgb, model, reader, saved, rays)
    affine = substitute_depth(raw_inverse, learned, valid, calibration)[0]["v1_global_affine"]
    slope, intercept = calibration["global_affine"]
    wide, _ = choose_wide_rotation(rotation, normals, valid)
    ruler = estimate_metric_scale(packet, raw_inverse.astype(np.float32), np.asarray(saved["intrinsic"]),
                                 slope, intercept, valid=valid)
    depth, multiplier = metric_multiplier(affine, valid, slope, intercept, calibration["clip_depth_blocks"], ruler)
    centers = invert(ray, depth, wide)
    if not np.array_equal(valid, (ids > 0) & np.isfinite(confidence) & np.isfinite(centers).all(-1)):
        raise ValueError(f"Multiplier changed the frozen foreground for {rgb}")
    build = build_from_centers(centers, ids, confidence, saved["materials"])
    return build, centers, confidence, valid, normals, wide, rays, dict(
        chart_count=len(packet["charts"]), ruler_applied=ruler["applied"], ruler_anchor_count=ruler["anchor_count"],
        ruler_reason=ruler["reason"], multiplier=multiplier["multiplier"],
    )


def patch_candidates(centers, confidence, valid, coordinates):
    samples = centers[valid]
    anchor = samples[confidence[valid].argmax()]
    points = np.rint(samples - anchor).astype(np.int64)
    lookup = {tuple(point): index for index, point in enumerate(coordinates.tolist())}
    candidate = np.full(valid.shape, -1, dtype=np.int32)
    candidate[valid] = [lookup[tuple(point)] for point in points.tolist()]
    counts = np.bincount(candidate[valid], minlength=len(coordinates))
    if not (counts > 0).all():
        raise ValueError("Recovered patch votes differ from the frozen output candidates")
    return candidate, counts


def axis_neighbors(coordinates):
    lookup = {tuple(point): index for index, point in enumerate(coordinates.tolist())}
    pairs = [(i, lookup[next_point]) for i, point in enumerate(coordinates.tolist())
             for axis in range(3) if (next_point := tuple(value + int(axis == j)
                                                       for j, value in enumerate(point))) in lookup]
    return np.asarray(pairs, dtype=np.int64).reshape(-1, 2)


def visible_normals(normals, wide, rays):
    """Orient the camera-space estimates toward the screenshot viewpoint, then snap signed axes."""
    camera_rays = np.concatenate((rays, np.ones_like(rays[..., :1])), axis=-1)
    toward = np.where((normals * camera_rays).sum(-1) > 0, -1, 1)
    world = np.nan_to_num(normals @ wide, nan=0, posinf=0, neginf=0)
    units = world * toward[..., None] / np.maximum(np.linalg.norm(world, axis=-1, keepdims=True), 1e-8)
    axes = np.abs(units).argmax(-1)
    along_axis = np.take_along_axis(units, axes[..., None], axis=-1)[..., 0]
    return axes, np.sign(along_axis), np.abs(along_axis)


def local_links(candidates, coordinates, normals, wide, rays, patch_rgb):
    """Find the best immediate image-space corroboration for each grid-6 candidate link."""
    best_tangent = np.zeros(len(coordinates))
    best_corner = np.zeros(len(coordinates))
    diagnostics = dict(neighboring_image_patch_pairs=0, grid_adjacent_image_patch_pairs=0,
                       tangent_patch_pairs=0, corner_patch_pairs=0)
    axes, signs, cosines = visible_normals(normals, wide, rays)
    for lhs, rhs in ((np.s_[:, :-1], np.s_[:, 1:]), (np.s_[:-1, :], np.s_[1:, :])):
        a, b = candidates[lhs], candidates[rhs]
        valid = (a >= 0) & (b >= 0) & (a != b)
        diagnostics["neighboring_image_patch_pairs"] += int(valid.sum())
        deltas = coordinates[b[valid]] - coordinates[a[valid]]
        adjacent = np.abs(deltas).sum(1) == 1
        diagnostics["grid_adjacent_image_patch_pairs"] += int(adjacent.sum())
        u, v = a[valid][adjacent], b[valid][adjacent]
        steps = deltas[adjacent]
        axis = np.abs(steps).argmax(1)
        direction = steps[np.arange(len(steps)), axis]
        axis_a, axis_b = axes[lhs][valid][adjacent], axes[rhs][valid][adjacent]
        sign_a, sign_b = signs[lhs][valid][adjacent], signs[rhs][valid][adjacent]
        reliability = np.minimum(cosines[lhs][valid][adjacent], cosines[rhs][valid][adjacent])
        absolute_rgb_change = np.abs(patch_rgb[lhs][valid][adjacent] - patch_rgb[rhs][valid][adjacent]).max(1)
        smooth = np.exp(-np.square(absolute_rgb_change / RGB_EDGE_SCALE))
        reliable = reliability >= MIN_NORMAL_COSINE

        tangent = reliable & (axis_a == axis_b) & (sign_a == sign_b) & (axis_a != axis)
        # A signed face pointing into the other voxel would be hidden by that voxel.
        corner = (reliable & (axis_a != axis_b) & ((axis_a != axis) | (sign_a != direction))
                  & ((axis_b != axis) | (sign_b != -direction)))
        for name, accepted, strength, best in (
            ("tangent", tangent, reliability * smooth, best_tangent),
            ("corner", corner, reliability * (1 - 0.5 * smooth), best_corner),
        ):
            diagnostics[f"{name}_patch_pairs"] += int(accepted.sum())
            np.maximum.at(best, u[accepted], strength[accepted])
            np.maximum.at(best, v[accepted], strength[accepted])
    diagnostics["candidates_with_tangent"] = int(np.count_nonzero(best_tangent))
    diagnostics["candidates_with_corner"] = int(np.count_nonzero(best_corner))
    return best_tangent, best_corner, diagnostics


def serialize(build):
    return (json.dumps(build, separators=(",", ":"), allow_nan=False) + "\n").encode()


def filtered_builds(build, centers, confidence, valid, normals, wide, rays, rgb):
    blocks = build["blocks"]
    count = len(blocks)
    budget = (4 * count + 4) // 5
    coordinates = np.asarray([block["xyz"] for block in blocks], dtype=np.int64)
    winner_confidence = np.asarray([block["material_score"] for block in blocks])
    candidates, support = patch_candidates(centers, confidence, valid, coordinates)
    pairs = axis_neighbors(coordinates)
    degree = np.bincount(pairs.ravel(), minlength=count)
    patch_rgb = F.avg_pool2d(native_rgb(rgb), PATCH_SIZE).permute(1, 2, 0).numpy()
    tangent, corner, diagnostics = local_links(candidates, coordinates, normals, wide, rays, patch_rgb)
    support_score = np.log2(1 + support)
    scores = {
        "confidence": winner_confidence,
        "support": support,
        "adjacency": support_score + 1.8 * degree / 6,
        "local_face": support_score + 1.1 * tangent + 0.7 * corner,
    }
    outputs = {}
    for arm, score in scores.items():
        x, y, z = coordinates.T
        keep = np.zeros(count, dtype=bool)
        keep[np.lexsort((z, y, x, -winner_confidence, -score))[:budget]] = True
        filtered = dict(build, blocks=[block for block, retained in zip(blocks, keep, strict=True) if retained])
        outputs[arm] = filtered, int(keep[pairs].all(1).sum())
    return outputs, budget, len(pairs), dict(**diagnostics, foreground_votes=int(valid.sum()))


def verify_replay(path, build):
    saved_bytes = path.read_bytes()
    replayed_bytes = serialize(build)
    # The original Windows script wrote with universal newline translation.
    if saved_bytes.endswith(b"\r\n"):
        replayed_bytes = replayed_bytes[:-1] + b"\r\n"
    if saved_bytes != replayed_bytes:
        raise ValueError(f"Frozen wide-multiplier build did not replay byte for byte: {path}")
    return sha256(saved_bytes).hexdigest(), sha256(replayed_bytes).hexdigest()


@torch.inference_mode()
def run(args):
    start = perf_counter()
    torch.set_num_threads(1)
    provenance = pinned_artifacts(args.prior, args.cohort, args.camera_run)
    entries = frozen_entries(args.prior, args.cohort)
    if args.limit is not None and not 1 <= args.limit <= len(entries):
        raise ValueError("Smoke prefix must contain between 1 and 36 frames")
    frozen = load_source_model(args.camera_run)
    for arm in ARMS:
        (args.out / arm).mkdir(parents=True)
    rows = []
    for name, rgb_sha, cached in entries[:args.limit]:
        frame_start = perf_counter()
        rgb = args.root / "frames" / name / "rgb.png"
        build, *source, chart = replay(rgb, rgb_sha, cached, args.prior / "charts", frozen)
        saved_build = args.prior / "builds" / MULTIPLIER / f"{name}.json"
        saved_sha, replayed_sha = verify_replay(saved_build, build)
        filter_start = perf_counter()
        outputs, budget, natural_pairs, links = filtered_builds(build, *source, rgb)
        filter_seconds = perf_counter() - filter_start
        arms = {}
        natural_count = len(build["blocks"])
        for arm, (filtered, pairs) in outputs.items():
            path = args.out / arm / f"{name}.json"
            data = serialize(filtered)
            path.write_bytes(data)
            output_count = len(filtered["blocks"])
            if output_count != budget:
                raise ValueError(f"Filter {arm} did not meet the common budget for {name}")
            arms[arm] = dict(output_count=output_count, sha256=sha256(data).hexdigest(), adjacent_pairs=pairs,
                             removed_count=natural_count - output_count, removed_adjacency_pairs=natural_pairs - pairs)
        rows.append(dict(id=name, rgb_sha256=rgb_sha, field_sha256=cached["field_sha256"],
                         charts_sha256=cached["charts_sha256"], saved_build_sha256=saved_sha,
                         replayed_build_sha256=replayed_sha, baseline_content_sha256=fingerprint(build),
                         hash_match=saved_sha == replayed_sha, natural_count=natural_count, budget=budget,
                         natural_adjacent_pairs=natural_pairs, arms=arms, chart=chart, local_evidence=links,
                         filter_seconds=filter_seconds, elapsed_seconds=perf_counter() - frame_start))
        print(f"Staged {len(rows)}/{len(entries[:args.limit])} {name}: {natural_count} to {budget}", flush=True)
    selector = Path(__file__)
    receipt = dict(
        complete=len(rows) == len(entries), smoke_prefix=args.limit, expected_frames=len(entries), frames=rows,
        arms=ARMS, inputs=provenance, dataset_root=str(args.root), torch=str(torch.__version__), cpu_threads=1,
        numpy=np.__version__, device="cpu", source_seconds=perf_counter() - start,
        filter_seconds=sum(row["filter_seconds"] for row in rows),
        budget_policy="Per-image ceil(4 × natural output count / 5), identical for all four filters.",
        selection_policy="Subset only. Winners, evidence patches, materials, coordinates, metadata and order preserved.",
        evidence_policy="RGB pixels, frozen checkpoints, RGB-derived face normals and depth, and verified source charts. "
                        "No truth, reference registration, capture camera records, or prior score rows are used.",
        adjacency_policy="Undirected face-sharing pairs in the complete or filtered candidate set as applicable.",
        local_face_policy=dict(
            image_links="Consecutive horizontal or vertical 4×4 source patches with different face-sharing XYZ votes.",
            cosine_threshold=MIN_NORMAL_COSINE,
            rgb_scale=RGB_EDGE_SCALE,
            reliability="Smaller of the two cosines to the closest signed lattice axes.",
            appearance="smooth = exp(-(largest absolute mean RGB channel difference / 0.18)^2), with RGB in [0,1].",
            tangent="Same signed normal, perpendicular to the lattice step. Weight = reliability × smooth.",
            corner="Distinct normal axes, and neither face points into its neighboring voxel. "
                   "Weight = reliability × (1 - 0.5 × smooth).",
            rationale="Use the strongest witness of each kind so an observed thin support can compete with a dense sheet. "
                      "A pronounced RGB transition suppresses planar continuation and does not veto distinct faces.",
        ),
        selector_sha256=digest(selector), code_sha256={
            name: digest(Path(function.__code__.co_filename)) for name, function in (
                ("rgb_predictor", predicted_fields), ("wide_pose", choose_wide_rotation),
                ("chart_gate", estimate_metric_scale), ("depth_multiplier", metric_multiplier),
                ("builder", build_from_centers),
            )
        },
    )
    (args.out / "source-receipt.json").write_bytes((json.dumps(receipt, indent=2, allow_nan=False) + "\n").encode())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name, default in (("root", DATASET_ROOT), ("prior", PREVIOUS_RUN), ("cohort", COHORT),
                          ("camera-run", CAMERA_RUN), ("out", DEFAULT_OUT)):
        parser.add_argument(f"--{name}", type=Path, default=default)
    parser.add_argument("--limit", type=int, help="Replay a frozen prefix for a separate smoke run")
    args = parser.parse_args()
    if args.out.exists() and any(args.out.iterdir()):
        parser.error("Use an empty output directory")
    run(args)


if __name__ == "__main__":
    main()
