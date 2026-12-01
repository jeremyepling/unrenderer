"""Audit projection drift against the capture camera on the three frozen landmarks."""

import argparse
from pathlib import Path
import sys

import numpy as np
import torch

from opening_filter import (
    CAMERA_RUN, COHORT, DATASET_ROOT, DEFAULT_OUT, MULTIPLIER, PREVIOUS_RUN, PROTOCOL_PATH,
    candidate_ranks, digest, frozen_entries, load_source_model, output_order, pinned_artifacts,
    ray_windows, read, replay, subset, verify_replay, write,
)
from opening_oracle import oracle_order
from opening_score import LANDMARKS, coordinates, fixed_score, inspect_cells, inspect_landmarks
from opening_sky import SKY_PROTOCOL_PATH, clear_sky
from training.dataset import frame
from unrenderer.camera_relative import patch_rays


def pixels(points, anchor, rotation, intrinsic):
    coordinates = (points + anchor) @ rotation.T @ intrinsic.T
    image = np.full_like(coordinates[:, :2], np.nan)
    valid = coordinates[:, 2] > 0
    image[valid] = coordinates[valid, :2] / coordinates[valid, 2:]
    return image


def drift(actual, estimated):
    delta = estimated - actual
    covered = np.isfinite(delta).all(1)
    delta = delta[covered]
    return dict(cube_centers=int(covered.sum()), median_signed_xy_pixels=np.median(delta, axis=0).tolist(),
                median_displacement_pixels=float(np.median(np.linalg.norm(delta, axis=1))))


def sky_sampling(xyz, anchor, rotation, intrinsic, rays, clear, protocol):
    seen = np.zeros(len(xyz), dtype=int)
    witness = np.zeros(len(xyz), dtype=int)
    for index, window, hits, _ in ray_windows(xyz, anchor, rotation, intrinsic, rays):
        seen[index] = hits.sum()
        witness[index] = (hits & clear[window]).sum()
    fraction = witness / np.maximum(1, seen)
    eligible = ((seen >= protocol["min_hit_rays"]) & (fraction >= protocol["min_contradiction_fraction"]))
    return fraction * eligible, eligible


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name, default in (("root", DATASET_ROOT), ("prior", PREVIOUS_RUN), ("cohort", COHORT),
                          ("camera-run", CAMERA_RUN), ("out", DEFAULT_OUT), ("axis", None)):
        parser.add_argument("--" + name, type=Path, default=default)
    args = parser.parse_args()
    torch.set_num_threads(1)
    protocol, sky_protocol = read(PROTOCOL_PATH), read(SKY_PROTOCOL_PATH)
    pinned_artifacts(args.prior, args.cohort, args.camera_run)
    source_path = args.out / "source-receipt.json"
    source = read(source_path)
    if not source["complete"] or digest(LANDMARKS) != protocol["prior_landmarks_sha256"]:
        raise ValueError("Expected the completed source-only receipt and unchanged landmark windows")
    cached = {name: (rgb_sha, entry) for name, rgb_sha, entry in frozen_entries(args.prior, args.cohort)}
    parent_rows = {row["id"]: row for row in read(args.prior / "scores.json")["frames"]}
    panel = {row["id"]: row for row in read(args.prior / "panel.json")["frames"]}
    axis_rows = {} if args.axis is None else {row["id"]: row for row in read(args.axis / "source-receipt.json")["frames"]}
    model = load_source_model(args.camera_run)
    intrinsic = np.asarray(model[2]["intrinsic"])
    cases = {}
    for name, landmark in read(LANDMARKS).items():
        entry = parent_rows[name]
        rgb, owners, visible = frame(args.root, entry, entry["split"])
        paths = (rgb.with_name(file) for file in ("labels.json", "labels.npz", "world-readback.json"))
        labels, native, world_path = paths
        if any(digest(path) != panel[name]["files"][path.name] for path in (labels, native, world_path)):
            raise ValueError(f"Landmark reference changed for {name}")
        camera = read(labels)["camera"]
        rgb_sha, cache_entry = cached[name]
        parent, centers, confidence, valid, _, rotation, rays, _ = replay(
            rgb, rgb_sha, cache_entry, args.prior / "charts", model)
        verify_replay(args.prior / "builds" / MULTIPLIER / f"{name}.json", parent)
        candidates = candidate_ranks(parent, centers, confidence, valid)
        true_rotation = np.asarray(camera["world_to_camera_rotation"])
        true_intrinsic = np.asarray(camera["K"])
        true_rays = patch_rays(model[2]["size"], true_intrinsic)
        true_eye = np.asarray(camera["eye_world"])
        shift = np.asarray(entry["scores"]["ordinary"][MULTIPLIER]["registration"])
        model_eye = shift + .5 - candidates.anchor
        true_anchor = shift + .5 - true_eye
        actual = pixels(candidates.xyz, true_anchor, true_rotation, true_intrinsic)
        estimated = pixels(candidates.xyz, candidates.anchor, rotation, intrinsic)
        angle = np.degrees(np.arccos(np.clip((np.trace(true_rotation @ rotation.T) - 1) / 2, -1, 1)))
        clear, aperture = clear_sky(rgb, valid, sky_protocol)
        truth = {tuple(block["xyz_world"]): block["block_id"] for block in visible.values()}
        with np.load(native, allow_pickle=False) as labels_npz:
            depth = labels_npz["depth_z"]
        _, exact, blockers = oracle_order(parent, shift, truth, camera, owners, depth, landmark, candidates.adjacency)
        trial_axis_shift = np.asarray(axis_rows.get(name, {}).get("fit", {}).get("trial_world_shift", (0., 0., 0.)))
        projections = dict(model=(candidates.anchor, rotation, intrinsic, rays),
                           model_chart_normal=(candidates.anchor + trial_axis_shift, rotation, intrinsic, rays),
                           capture=(true_anchor, true_rotation, true_intrinsic, true_rays))
        sky_results = {}
        for mode, mask in (("all_sky", clear), ("interior_sky", aperture)):
            sky_rows = {}
            for name_projection, projection in projections.items():
                penalty, eligible = sky_sampling(candidates.xyz, *projection, mask, protocol)
                adjusted = candidates.adjacency - protocol["soft_penalty"] * penalty
                order = output_order(candidates.xyz, candidates.material_score, adjusted)
                sky_rows[name_projection] = dict(eligible=int(eligible.sum()), exact_eligible=int((eligible & exact).sum()),
                                                 oracle_blocker_eligible=int((eligible & blockers).sum()),
                                                 oracle_blockers_retained=int(blockers[order[:candidates.budget]].sum()))
                if name_projection == "capture":
                    filtered = subset(parent, order, candidates.budget)
                    placed = coordinates(filtered, shift)
                    world = {tuple(block[axis] for axis in "xyz") for block in read(world_path)}
                    sky_rows[name_projection].update(
                        scores=fixed_score(entry, filtered, owners, visible, truth, tuple(shift.tolist())),
                        cells=inspect_cells(landmark, world, truth, dict(diagnostic=placed)),
                        windows=inspect_landmarks(landmark, owners, depth, visible, camera, dict(diagnostic=placed)),
                    )
            sky_results[mode] = sky_rows
        cases[name] = dict(candidates=len(candidates.xyz), oracle_blockers=int(blockers.sum()),
                           model_vs_capture_rotation_degrees=float(angle),
                           model_eye_minus_capture_eye_blocks=(model_eye - true_eye).tolist(),
                           model=drift(actual, estimated), chart_normal_shift_blocks=trial_axis_shift.tolist(),
                           chart_normal=drift(actual, pixels(candidates.xyz, candidates.anchor + trial_axis_shift,
                                                             rotation, intrinsic)), sky=sky_results)

    write(args.out / "projection-audit.json", dict(
        policy="Capture camera and world alignment are read only for this diagnostic. Sky support always comes from RGB.",
        code_sha256=digest(Path(__file__)), source_receipt_sha256=digest(source_path), cases=cases,
        command=[sys.executable, *sys.argv],
    ))


if __name__ == "__main__":
    main()
