"""Stage source-only opening filters for the frozen 36-image product panel."""

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "product-neighbor-filter"))
from neighbor_filter import (
    CAMERA_RUN, COHORT, COHORT_SHA, DATASET_ROOT, DEFAULT_OUT as NEIGHBOR_RUN,
    MULTIPLIER, PANEL_SHA, PREVIOUS_RUN, axis_neighbors, frozen_entries,
    load_source_model, patch_candidates, pinned_artifacts, replay, serialize, verify_replay,
)
from training.dataset import digest
from unrenderer.camera_relative import PATCH_SAMPLE_CENTER, PATCH_SIZE


HERE = Path(__file__).resolve().parent
PROTOCOL_PATH = HERE / "opening_protocol.json"
DEFAULT_OUT = NEIGHBOR_RUN.parent / "product-pattern-and-openings-36" / "opening"
CORNER_OFFSETS = np.array([[x, y, z] for x in [-.5, .5] for y in [-.5, .5] for z in [-.5, .5]])


@dataclass(frozen=True)
class Candidates:
    xyz: np.ndarray
    anchor: np.ndarray
    owners: np.ndarray
    support: np.ndarray
    adjacency: np.ndarray
    material_score: np.ndarray
    budget: int


def read(path):
    return json.loads(path.read_bytes())


def write(path, data):
    path.write_bytes((json.dumps(data, indent=2, allow_nan=False) + "\n").encode())


def ray_windows(coordinates, anchor, rotation, intrinsic, rays):
    """Intersect actual source patch-center rays with the model-local unit cubes."""
    # Build coordinates refer to centers after rounding relative to the winning vote.
    centers = coordinates + anchor
    corners = (centers[:, None, :] + CORNER_OFFSETS) @ rotation.T
    projected = corners @ intrinsic.T
    in_front = (projected[..., 2] > 0).all(1)
    pixels = projected[..., :2] / np.where(in_front[:, None], projected[..., 2], 1)[..., None]
    patch = (pixels - PATCH_SAMPLE_CENTER) / PATCH_SIZE
    bounds_lo = np.ceil(patch.min(1) - 1e-8).astype(int)
    bounds_hi = np.floor(patch.max(1) + 1e-8).astype(int)
    height, width = rays.shape[:2]
    bounds_lo = np.maximum(bounds_lo, 0)
    bounds_hi = np.minimum(bounds_hi, (width - 1, height - 1))

    world_rays = np.concatenate((rays, np.ones_like(rays[..., :1])), axis=-1) @ rotation
    inverse_rays = 1 / np.where(np.abs(world_rays) > 1e-14, world_rays, 1e-14)
    for index in np.flatnonzero(in_front & (bounds_lo <= bounds_hi).all(1)):
        left, top = bounds_lo[index]
        right, bottom = bounds_hi[index]
        window = np.s_[top:bottom + 1, left:right + 1]
        a = (centers[index] - .5) * inverse_rays[window]
        b = (centers[index] + .5) * inverse_rays[window]
        enter = np.maximum(0, np.minimum(a, b).max(-1))
        exit_ = np.maximum(a, b).min(-1)
        yield index, window, enter <= exit_, exit_


def deeper_witness(source_owner, index, surface_depth, exit_, clearance):
    return ((source_owner >= 0) & (source_owner != index) & (surface_depth > exit_ + clearance))


def free_space_evidence(coordinates, anchor, rotation, intrinsic, rays, center_depth, owners, protocol):
    """Count source rays whose estimated first visible surface is behind a candidate cube."""
    # Convert predicted block center Z to a conservative visible-face depth proxy.
    first_surface_proxy = center_depth - .5 * np.abs(rotation[2]).sum()
    sampled = np.zeros(len(coordinates), dtype=int)
    witnessed = np.zeros(len(coordinates), dtype=int)
    own = np.zeros(len(coordinates), dtype=int)
    for index, window, hit, exit_ in ray_windows(coordinates, anchor, rotation, intrinsic, rays):
        source_owner = owners[window]
        sampled[index] = hit.sum()
        own[index] = (hit & (source_owner == index)).sum()
        witness = deeper_witness(source_owner, index, first_surface_proxy[window], exit_, protocol["clearance_blocks"])
        witnessed[index] = (hit & witness).sum()
    return sampled, witnessed, own


def output_order(coordinates, material_score, score, postpone=None):
    x, y, z = coordinates.T
    keys = (z, y, x, -material_score, -score)
    if postpone is not None:
        keys += (postpone,)
    return np.lexsort(keys)


def subset(build, ordered_indices, budget):
    keep = np.zeros(len(build["blocks"]), dtype=bool)
    keep[ordered_indices[:budget]] = True
    return dict(build, blocks=[block for block, retained in zip(build["blocks"], keep, strict=True) if retained])


def candidate_ranks(build, centers, confidence, valid):
    xyz = np.asarray([block["xyz"] for block in build["blocks"]])
    material_score = np.asarray([block["material_score"] for block in build["blocks"]])
    owners, support = patch_candidates(centers, confidence, valid, xyz)
    pairs = axis_neighbors(xyz)
    degree = np.bincount(pairs.ravel(), minlength=len(xyz))
    adjacency = np.log2(1 + support) + 1.8 * degree / 6
    anchor = centers[valid][confidence[valid].argmax()]
    budget = (4 * len(xyz) + 4) // 5
    return Candidates(xyz, anchor, owners, support, adjacency, material_score, budget)


def depth_orders(candidates, centers, rotation, intrinsic, rays, protocol):
    # Orthogonal inversion of the parent's center projection recovers the metric Z field.
    center_depth = centers @ rotation[2]
    sampled, witnessed, own = free_space_evidence(
        candidates.xyz, candidates.anchor, rotation, intrinsic, rays, center_depth, candidates.owners, protocol)
    fraction = witnessed / np.maximum(1, sampled)
    eligible = ((sampled >= protocol["min_hit_rays"])
                & (fraction >= protocol["min_contradiction_fraction"]))
    adjacency = candidates.adjacency
    scores = {
        "support": (candidates.support, None),
        "adjacency": (adjacency, None),
        "depth_soft": (adjacency - protocol["soft_penalty"] * fraction * eligible, None),
        "depth_priority": (adjacency, eligible),
    }
    orders = {arm: output_order(candidates.xyz, candidates.material_score, score, postpone)
              for arm, (score, postpone) in scores.items()}
    evidence = dict(sampled=sampled, witnessed=witnessed, own_ray_hits=own, eligible=eligible,
                    support=candidates.support, adjacency=adjacency)
    return orders, evidence


@torch.inference_mode()
def stage(args):
    started = perf_counter()
    torch.set_num_threads(1)
    protocol = read(PROTOCOL_PATH)
    if protocol["panel_sha256"] != PANEL_SHA or protocol["cohort_sha256"] != COHORT_SHA:
        raise ValueError("Opening protocol disagrees with its parent panel")
    old_receipt_path = args.neighbor / "source-receipt.json"
    if digest(old_receipt_path) != protocol["baseline_source_receipt_sha256"]:
        raise ValueError("Prior source receipt differs from the locked protocol")
    old_rows = {row["id"]: row for row in read(old_receipt_path)["frames"]}
    artifacts = pinned_artifacts(args.prior, args.cohort, args.camera_run)
    inputs = frozen_entries(args.prior, args.cohort)
    if set(old_rows) != {name for name, _, _ in inputs}:
        raise ValueError("Prior source receipt must cover the complete frozen panel")
    frozen = load_source_model(args.camera_run)
    intrinsic = np.asarray(frozen[2]["intrinsic"])
    arms = (*protocol["controls"], *protocol["arms"])
    for name in (*arms, "evidence"):
        (args.out / name).mkdir(parents=True, exist_ok=False)

    rows = []
    for name, rgb_sha, cached in inputs:
        rgb = args.root / "frames" / name / "rgb.png"
        build, centers, confidence, valid, _, rotation, rays, chart = replay(
            rgb, rgb_sha, cached, args.prior / "charts", frozen)
        parent_path = args.prior / "builds" / MULTIPLIER / f"{name}.json"
        parent_sha, _ = verify_replay(parent_path, build)
        candidates = candidate_ranks(build, centers, confidence, valid)
        orders, evidence = depth_orders(candidates, centers, rotation, intrinsic, rays, protocol)
        eligible = evidence["eligible"]
        budget = candidates.budget
        receipt = {}
        for arm, ordering in orders.items():
            path = args.out / arm / f"{name}.json"
            path.write_bytes(serialize(subset(build, ordering, budget)))
            sha = digest(path)
            if arm in protocol["controls"]:
                old_sha = old_rows[name]["arms"][arm]["sha256"]
                if sha != old_sha or digest(args.neighbor / arm / path.name) != old_sha:
                    raise ValueError(f"{arm} control did not replay byte-for-byte for {name}")
            receipt[arm] = dict(sha256=sha, outputs=budget,
                                eligible_retained=int(eligible[ordering[:budget]].sum()))
        evidence_path = args.out / "evidence" / f"{name}.npz"
        np.savez_compressed(evidence_path, **evidence)
        rows.append(dict(id=name, rgb_sha256=rgb_sha, parent_sha256=parent_sha, source_chart=chart,
                         evidence_sha256=digest(evidence_path), arms=receipt, candidates=len(candidates.xyz),
                         budget=budget, eligible=int(eligible.sum()), sampled_rays=int(evidence["sampled"].sum()),
                         evidence_zero_rays=int((evidence["sampled"] == 0).sum()),
                         witnessed_rays=int(evidence["witnessed"].sum())))
        print(f"Staged {len(rows)}/36 {name} with {eligible.sum()} eligible of {len(candidates.xyz)}", flush=True)

    receipt = dict(complete=len(rows) == 36, protocol=protocol, protocol_sha256=digest(PROTOCOL_PATH),
                   filter_sha256=digest(Path(__file__)), parent_replay_sha256=digest(
                       Path(replay.__code__.co_filename)), input_artifacts=artifacts, frames=rows, arms=arms,
                   torch=str(torch.__version__), numpy=np.__version__, device="cpu", cpu_threads=1,
                   elapsed_seconds=perf_counter() - started, dataset_root=str(args.root),
                   command=[sys.executable, *sys.argv])
    write(args.out / "source-receipt.json", receipt)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name, default in (("root", DATASET_ROOT), ("prior", PREVIOUS_RUN), ("cohort", COHORT),
                          ("camera-run", CAMERA_RUN), ("neighbor", NEIGHBOR_RUN), ("out", DEFAULT_OUT)):
        parser.add_argument("--" + name, type=Path, default=default)
    stage(parser.parse_args())


if __name__ == "__main__":
    main()
