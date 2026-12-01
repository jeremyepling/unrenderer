"""Refine model-local camera projection using only verified source chart cells."""

import argparse
from dataclasses import dataclass
from pathlib import Path
import re
import sys
from time import perf_counter

import numpy as np
import torch

from opening_filter import (
    CAMERA_RUN, COHORT, DATASET_ROOT, DEFAULT_OUT, MULTIPLIER, PREVIOUS_RUN, PROTOCOL_PATH,
    candidate_ranks, deeper_witness, digest, frozen_entries, load_source_model, output_order,
    pinned_artifacts, ray_windows, read, replay, serialize, subset, verify_replay, write,
)
from opening_sky import SKY_PROTOCOL_PATH, clear_sky
from opening_transfer import transfer_entries
from unrenderer.camera_relative import PATCH_SAMPLE_CENTER, PATCH_SIZE


CHART_PROTOCOL_PATH = Path(__file__).with_name("opening_chart_protocol.json")
AXIS_PROTOCOL_PATH = Path(__file__).with_name("opening_axis_protocol.json")


@dataclass(frozen=True)
class ChartMatches:
    source_id: str
    homography: np.ndarray
    camera_plane: np.ndarray
    ticks: np.ndarray
    offsets: np.ndarray
    fold: np.ndarray
    normal_axis: int


def observed_cells(chart, config):
    return sorted({(cell["u"], cell["v"]) for cell in chart["cells"] if not cell.get("fallback")
                   and cell.get("confidence", 0) >= config["cell_min_confidence"]
                   and cell.get("observed_fraction", cell.get("mask_coverage", 0))
                   >= config["cell_min_observed_fraction"]})


def match_chart(chart, candidates, rotation, intrinsic, config):
    """Pair a measured chart face center with its dominant same-source cube vote."""
    if chart["method"] not in ("independent-texture-fold", "connected-source-atlas"):
        return None
    cells = observed_cells(chart, config)
    if len(cells) < config["min_chart_cells"]:
        return None
    if max(len({cell[axis] for cell in cells}) for axis in (0, 1)) < config["min_chart_long_axis_span"]:
        return None
    homography = np.asarray(chart["H"], dtype=float)
    normal = np.asarray(chart["normal_camera"], dtype=float)
    if (homography.shape != (3, 3) or normal.shape != (3,) or not np.isfinite(homography).all()
            or not np.isfinite(normal).all() or np.linalg.norm(normal) < 1e-8
            or abs(np.linalg.det(homography)) < 1e-10):
        return None
    normal /= np.linalg.norm(normal)
    camera_plane = np.linalg.solve(intrinsic, homography)
    basis = camera_plane[:, :2]
    lengths = np.linalg.norm(basis, axis=0)
    if lengths.min() < 1e-8 or lengths.max() / lengths.min() > config["max_axis_scale_ratio"]:
        return None
    u, v = (basis / lengths).T
    cross = np.cross(u, v)
    if (abs(u @ v) > config["max_axis_cosine"]
            or abs(cross @ normal) / np.linalg.norm(cross) < config["min_axis_normal_agreement"]):
        return None
    world_normal = normal @ rotation
    axis = np.abs(world_normal).argmax()
    if abs(world_normal[axis]) < config["min_snapped_normal_cosine"]:
        return None
    snapped = np.zeros(3)
    snapped[axis] = np.sign(world_normal[axis])

    ticks = np.asarray(cells)
    uv = np.column_stack((ticks + .5, np.ones(len(ticks))))
    image = uv @ homography.T
    face = uv @ camera_plane.T
    sign = np.sign(np.median(face[:, 2]))
    camera_plane *= sign / lengths.mean()
    face = uv @ camera_plane.T
    lo, hi = config["chart_depth_blocks"]
    accepted = ((face[:, 2] >= lo) & (face[:, 2] <= hi)
                & (-(face @ normal) >= config["min_face_facing_cosine"] * np.linalg.norm(face, axis=1)))
    center_world = face @ rotation - .5 * snapped
    patch = np.rint((image[accepted, :2] / image[accepted, 2:] - PATCH_SAMPLE_CENTER) / PATCH_SIZE).astype(int)
    radius = config["model_vote_window_radius_patches"]
    height, width = candidates.owners.shape
    matched = {}
    for (x, y), tick, from_chart in zip(patch, ticks[accepted], center_world[accepted], strict=True):
        if not (radius <= x < width - radius and radius <= y < height - radius):
            continue
        local = candidates.owners[y - radius:y + radius + 1, x - radius:x + radius + 1]
        ids, counts = np.unique(local[local >= 0], return_counts=True)
        if not len(ids) or counts.max() < config["min_consensus_votes"]:
            continue
        index = ids[counts.argmax()]
        offset = from_chart - (candidates.xyz[index] + candidates.anchor)
        rank = (-int(counts.max()), float(np.linalg.norm(offset)))
        if index not in matched or rank < matched[index][0]:
            matched[index] = (rank, tick, offset)
    if not matched:
        return None
    _, ticks, offsets = zip(*matched.values())
    ticks = np.asarray(ticks)
    fold = ticks.sum(1) % 2
    if min(np.bincount(fold, minlength=2)) < config["min_cells_per_chart_per_fold"]:
        return None
    source_id = re.sub(r"(?:~p\d+|-wall-\d+)+$", "", chart["id"])
    return ChartMatches(source_id, homography, camera_plane, ticks, np.asarray(offsets), fold, int(axis))


def chart_matches(candidates, rotation, intrinsic, charts, config):
    best = {}
    for chart in charts:
        match = match_chart(chart, candidates, rotation, intrinsic, config)
        if match is not None and (match.source_id not in best or len(match.ticks) > len(best[match.source_id].ticks)):
            best[match.source_id] = match
    return list(best.values())


def refine(matches, config):
    summary = dict(applied=False, matched_charts=len(matches), matched_cells=sum(len(m.ticks) for m in matches))
    if not matches:
        return np.zeros(3), [], dict(**summary, reason="no chart had matched votes on both folds")
    if len(matches) == 1:
        only = matches[0]
        if (min(np.bincount(only.fold)) < config["single_chart_min_cells_per_fold"]
                or min(len(set(only.ticks[:, ax])) for ax in (0, 1)) < config["single_chart_min_unique_ticks_per_axis"]):
            return np.zeros(3), [], dict(**summary, reason="single chart lacked broad independent coverage")
    fit = [m.offsets[m.fold == 0] for m in matches]
    verify = [m.offsets[m.fold == 1] for m in matches]
    if min(sum(map(len, fit)), sum(map(len, verify))) < config["min_cells_total_per_fold"]:
        return np.zeros(3), [], dict(**summary, reason="too few independent chart-cell matches")
    chart_offsets = np.asarray([np.median(offsets, axis=0) for offsets in fit])
    adjustment = np.median(chart_offsets, axis=0)
    disagreement = float(np.linalg.norm(chart_offsets - adjustment, axis=1).max())
    size = float(np.linalg.norm(adjustment))
    verify_residual = np.concatenate(verify)
    before = float(np.median(np.linalg.norm(verify_residual, axis=1)))
    after = float(np.median(np.linalg.norm(verify_residual - adjustment, axis=1)))
    worst_chart = max(float(np.median(np.linalg.norm(offsets - adjustment, axis=1))) for offsets in verify)
    summary.update(trial_world_shift=adjustment.tolist(), shift_blocks=size, chart_disagreement_blocks=disagreement,
                   validation_before_blocks=before, validation_after_blocks=after, worst_chart_blocks=worst_chart)
    if disagreement > config["max_chart_median_disagreement_blocks"] or size > config["max_origin_adjustment_blocks"]:
        return np.zeros(3), [], dict(**summary, reason="independent chart shifts disagreed or exceeded the bound")
    if (before - after < max(config["min_validation_improvement_blocks"], config["min_validation_improvement_fraction"] * before)
            or worst_chart > config["max_validation_residual_blocks"]):
        return np.zeros(3), [], dict(**summary, reason="held-out chart cells did not corroborate the shift")
    return adjustment, matches, dict(summary, applied=True, reason="held-out source chart cells corroborated the shift")


def refine_along_normals(matches, config):
    adjustment = np.zeros(3)
    admitted = []
    axes = []
    for axis in range(3):
        charts = [match for match in matches if match.normal_axis == axis]
        summary = dict(axis=axis, charts=len(charts), applied=False)
        axes.append(summary)
        if len(charts) < config["min_chart_count"]:
            summary["reason"] = "too few independent charts on this axis"
            continue
        fit = np.asarray([np.median(m.offsets[m.fold == 0, axis]) for m in charts])
        verify = np.asarray([np.median(m.offsets[m.fold == 1, axis]) for m in charts])
        trial = float(np.median(fit))
        before, after = np.abs(verify), np.abs(verify - trial)
        wiggle = config["max_heldout_median_disagreement_blocks"]
        inliers = ((np.abs(fit - trial) <= wiggle) & (after <= wiggle)
                   & (before - after >= np.maximum(config["min_validation_improvement_blocks"],
                                                   config["min_validation_improvement_fraction"] * before)))
        summary.update(trial_blocks=trial, corroborating_charts=int(inliers.sum()),
                       fit_chart_offsets=fit.tolist(), heldout_chart_offsets=verify.tolist())
        if not config["min_shift_blocks"] <= abs(trial) <= config["max_shift_blocks"]:
            summary["reason"] = "shift is too small or exceeds the model-local bound"
            continue
        if inliers.sum() / len(charts) < config["min_independent_chart_fraction"]:
            summary["reason"] = "held-out chart offsets did not consistently corroborate the shift"
            continue
        adjustment[axis] = trial
        admitted.extend(chart for chart, keep in zip(charts, inliers, strict=True) if keep)
        summary.update(applied=True, reason="held-out source charts corroborated this normal component")
    reason = "source chart-normal correction applied" if admitted else "no component had strong enough source chart agreement"
    return adjustment, admitted, dict(applied=bool(admitted), reason=reason, axes=axes,
                                      matched_charts=len(matches), trial_world_shift=adjustment.tolist())


def visible_chart_depth(matches, adjustment, valid, config, normal_only):
    """Rasterize only trusted chart cell interiors, in the actual source patch grid."""
    depth = np.full(valid.shape, np.inf)
    y, x = np.indices(valid.shape)
    pixels = np.stack((PATCH_SIZE * x + PATCH_SAMPLE_CENTER, PATCH_SIZE * y + PATCH_SAMPLE_CENTER,
                       np.ones_like(x)), axis=-1)
    margin = config["chart_interior_border_fraction"]
    for match in matches:
        residual = match.offsets - adjustment
        distance = (np.abs(residual[:, match.normal_axis]) if normal_only else np.linalg.norm(residual, axis=1))
        reliable = distance <= config["max_chart_cell_residual_blocks"]
        if not reliable.any():
            continue
        chosen = match.ticks[reliable]
        low, high = chosen.min(0), chosen.max(0)
        hom = pixels @ np.linalg.inv(match.homography).T
        with np.errstate(invalid="ignore", divide="ignore"):
            uv = hom[..., :2] / hom[..., 2:]
        inside = valid & ((uv >= low) & (uv < high + 1)).all(-1)
        values = uv[inside]
        whole = np.floor(values).astype(int)
        within = values - whole
        stride = high[1] - low[1] + 1
        keys = whole[:, 0] * stride + whole[:, 1]
        chosen_keys = chosen[:, 0] * stride + chosen[:, 1]
        observed = (np.isin(keys, chosen_keys) & ((within >= margin) & (within <= 1 - margin)).all(-1))
        checked = np.column_stack((values[observed], np.ones(observed.sum()))) @ match.camera_plane[2]
        current = depth[inside]
        current[observed] = np.minimum(current[observed], checked)
        depth[inside] = current
    return depth


def reprojected_orders(candidates, centers, rotation, intrinsic, rays, valid, sky, matches, shift, depth_policy, config,
                       *, normal_only):
    """Compare directed contradiction using the same output rank with a source-refined origin."""
    from opening_sky import sky_ranks

    orders, _ = sky_ranks(candidates, centers, rotation, intrinsic, rays, sky, sky, depth_policy)
    controls = {arm: orders[arm] for arm in ("adjacency", "depth_soft", "sky_depth_soft")}
    if not matches:
        return dict(controls, projection_depth_soft=controls["depth_soft"],
                    projection_chart_depth_soft=controls["depth_soft"],
                    projection_sky_depth_soft=controls["sky_depth_soft"]), 0

    chart_depth = visible_chart_depth(matches, shift, valid & ~sky, config, normal_only)
    center_surface = (centers + shift) @ rotation[2] - .5 * np.abs(rotation[2]).sum()
    counts = np.zeros((3, len(candidates.xyz)), dtype=int)
    sampled = np.zeros(len(candidates.xyz), dtype=int)
    for i, window, hit, rear in ray_windows(candidates.xyz, candidates.anchor + shift, rotation, intrinsic, rays):
        sampled[i] = hit.sum()
        owner = candidates.owners[window]
        clearance = depth_policy["clearance_blocks"]
        model_witness = deeper_witness(owner, i, center_surface[window], rear, clearance)
        chart_witness = np.isfinite(chart_depth[window]) & deeper_witness(owner, i, chart_depth[window], rear, clearance)
        for count, mask in zip(counts, (model_witness, model_witness | sky[window], model_witness | chart_witness), strict=True):
            count[i] = (hit & mask).sum()
    for arm, count in zip(config["arms"], counts, strict=True):
        fraction = count / np.maximum(1, sampled)
        evidence = ((sampled >= depth_policy["min_hit_rays"]) & (fraction >= depth_policy["min_contradiction_fraction"]))
        score = candidates.adjacency - depth_policy["soft_penalty"] * fraction * evidence
        controls[arm] = output_order(candidates.xyz, candidates.material_score, score)
    return controls, int(np.isfinite(chart_depth).sum())


@torch.inference_mode()
def stage(args):
    start = perf_counter()
    torch.set_num_threads(1)
    protocol, sky_protocol, chart_config = (read(path) for path in (PROTOCOL_PATH, SKY_PROTOCOL_PATH, CHART_PROTOCOL_PATH))
    axis_config = read(AXIS_PROTOCOL_PATH) if args.normal_axis else None
    artifacts = pinned_artifacts(args.prior, args.cohort, args.camera_run)
    frozen = load_source_model(args.camera_run)
    intrinsic = np.asarray(frozen[2]["intrinsic"])
    if args.transfer is None:
        fixed = frozen_entries(args.prior, args.cohort)
        cache, parents = args.prior / "charts", args.prior / "builds" / MULTIPLIER
        known = DEFAULT_OUT / "sky" / "frontal"
    else:
        entries, cached, panel_sha, cache_sha = transfer_entries(args.transfer)
        fixed = [(row["id"], row["files"]["rgb.png"], cached[row["id"]]) for row in entries]
        cache, parents = args.transfer / "charts", args.transfer / "builds" / "multiplier"
        known = DEFAULT_OUT / "sky" / "angle"
    known_receipt = {row["id"]: row for row in read(known / "source-receipt.json")["frames"]}
    arms = ("adjacency", "depth_soft", "sky_depth_soft", *chart_config["arms"])
    for arm in (*arms, "evidence"):
        (args.out / arm).mkdir(parents=True, exist_ok=False)
    rows = []
    for name, rgb_sha, cached in fixed:
        rgb = args.root / "frames" / name / "rgb.png"
        build, centers, confidence, valid, _, rotation, rays, chart = replay(rgb, rgb_sha, cached, cache, frozen)
        parent_sha, _ = verify_replay(parents / f"{name}.json", build)
        candidates = candidate_ranks(build, centers, confidence, valid)
        source_charts = read(cache / name / "charts.json")["charts"]
        sky, _ = clear_sky(rgb, valid, sky_protocol)
        matches = chart_matches(candidates, rotation, intrinsic, source_charts, chart_config)
        if axis_config is None:
            shift, matches, diagnostic = refine(matches, chart_config)
        else:
            shift, matches, diagnostic = refine_along_normals(matches, axis_config)
        orders, chart_rays = reprojected_orders(candidates, centers, rotation, intrinsic, rays, valid, sky, matches, shift,
                                                protocol, chart_config, normal_only=args.normal_axis)
        hashes = {}
        for arm in arms:
            path = args.out / arm / f"{name}.json"
            path.write_bytes(serialize(subset(build, orders[arm], candidates.budget)))
            hashes[arm] = digest(path)
            if arm in ("adjacency", "depth_soft", "sky_depth_soft"):
                expected = known_receipt[name]["arms"][arm]
                expected = expected["sha256"] if isinstance(expected, dict) else expected
                if hashes[arm] != expected or hashes[arm] != digest(known / arm / path.name):
                    raise ValueError(f"Projection control failed byte parity for {name}/{arm}")
        row = dict(id=name, rgb_sha256=rgb_sha, parent_sha256=parent_sha, chart=chart, fit=diagnostic,
                   chart_supported_patch_rays=chart_rays)
        if args.transfer is None:
            evidence_path = args.out / "evidence" / f"{name}.npz"
            evidence_path.write_bytes((known / "evidence" / evidence_path.name).read_bytes())
            row.update(evidence_sha256=digest(evidence_path), candidates=len(candidates.xyz), budget=candidates.budget,
                       arms={arm: dict(sha256=sha, outputs=candidates.budget) for arm, sha in hashes.items()})
        else:
            row.update(outputs=candidates.budget, arms=hashes)
        rows.append(row)
        print(f"Staged {len(rows)}/{len(fixed)} {name} with chart fit {diagnostic['applied']}: {diagnostic['reason']}", flush=True)
    receipt = dict(complete=len(rows) == len(fixed), frames=rows, arms=arms, protocol=protocol,
                   protocol_sha256=digest(PROTOCOL_PATH), sky_protocol_sha256=digest(SKY_PROTOCOL_PATH),
                   chart_protocol=chart_config, chart_protocol_sha256=digest(CHART_PROTOCOL_PATH),
                   input_artifacts=artifacts, code_sha256=digest(Path(__file__)), seconds=perf_counter() - start,
                   device="cpu", command=[sys.executable, *sys.argv])
    if args.transfer is not None:
        receipt.update(panel_sha256=panel_sha, cache_sha256=cache_sha)
    if axis_config is not None:
        receipt.update(axis_protocol=axis_config, axis_protocol_sha256=digest(AXIS_PROTOCOL_PATH))
    write(args.out / "source-receipt.json", receipt)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name, default in (("root", DATASET_ROOT), ("prior", PREVIOUS_RUN), ("cohort", COHORT),
                          ("camera-run", CAMERA_RUN), ("transfer", None), ("out", None)):
        parser.add_argument("--" + name, type=Path, default=default, required=name == "out")
    parser.add_argument("--normal-axis", action="store_true")
    stage(parser.parse_args())


if __name__ == "__main__":
    main()
