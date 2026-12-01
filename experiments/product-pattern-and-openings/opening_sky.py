"""Stage exploratory sky-pixel opening filters with the same cube projection and budget."""

import argparse
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
from PIL import Image
import torch

from opening_filter import (
    CAMERA_RUN, COHORT, DATASET_ROOT, DEFAULT_OUT, MULTIPLIER, PREVIOUS_RUN, PROTOCOL_PATH,
    candidate_ranks, deeper_witness, digest, frozen_entries, load_source_model, output_order,
    pinned_artifacts, ray_windows, read, replay, serialize, subset, verify_replay, write,
)
from opening_transfer import transfer_entries
from unrenderer.camera_relative import PATCH_SIZE


SKY_PROTOCOL_PATH = Path(__file__).with_name("opening_sky_protocol.json")


def clear_sky(rgb, valid, config):
    """Recognize a clear-blue source patch using independent side-border agreement."""
    with Image.open(rgb) as photo:
        colors = np.array(photo.convert("RGB"), dtype=np.int16)
    height, width, _ = colors.shape
    edge = config["row_border_width_px"]
    tol = config["rgb_tolerance"]
    sample = colors[:, 0]
    tolerance_ok = ((np.abs(colors[:, :edge] - sample[:, None]).max(axis=(1, 2)) <= tol)
                    & (np.abs(colors[:, -edge:] - sample[:, None]).max(axis=(1, 2)) <= tol))
    red, green, blue = sample.T
    row_ok = (tolerance_ok & (blue >= config["blue_minimum"])
              & (blue - red >= config["blue_minus_red_minimum"])
              & (green - red >= config["green_minus_red_minimum"]))
    pixel_sky = row_ok[:, None] & (np.abs(colors - sample[:, None]).max(axis=-1) <= tol)
    clear = pixel_sky.reshape(height // PATCH_SIZE, PATCH_SIZE, width // PATCH_SIZE, PATCH_SIZE).all(axis=(1, 3))
    if clear.shape != valid.shape:
        raise ValueError(f"Source RGB patch grid differs from the frozen model: {rgb}")
    interior = np.zeros_like(clear)
    support = valid & ~clear
    span = int(clear.shape[1] * config["aperture_max_side_distance_fraction"])
    for y in range(clear.shape[0]):
        known = np.flatnonzero(support[y])
        sky = np.flatnonzero(clear[y])
        next_index = np.searchsorted(known, sky)
        both = (next_index > 0) & (next_index < len(known))
        sky, next_index = sky[both], next_index[both]
        near_both = ((sky - known[next_index - 1] <= span) & (known[next_index] - sky <= span))
        interior[y, sky[near_both]] = True
    return clear, interior


def sky_ranks(candidates, centers, rotation, intrinsic, rays, clear, aperture, protocol):
    first_surface_proxy = centers @ rotation[2] - .5 * np.abs(rotation[2]).sum()
    n = len(candidates.xyz)
    sampled = np.zeros(n, dtype=np.int32)
    witness_counts = {arm: np.zeros(n, dtype=np.int32) for arm in (
        "sky_soft", "aperture_soft", "sky_depth_soft", "aperture_depth_soft", "depth_soft",
    )}
    for index, window, hit, exit_ in ray_windows(candidates.xyz, candidates.anchor, rotation, intrinsic, rays):
        sampled[index] = hit.sum()
        sky, interior = clear[window], aperture[window]
        depth = deeper_witness(candidates.owners[window], index, first_surface_proxy[window], exit_,
                               protocol["clearance_blocks"])
        masks = (sky, interior, sky | depth, interior | depth, depth)
        for count, witness in zip(witness_counts.values(), masks, strict=True):
            count[index] = (hit & witness).sum()
    orders, eligible = {}, {}
    for arm, witness in witness_counts.items():
        fraction = witness / np.maximum(1, sampled)
        keep = ((sampled >= protocol["min_hit_rays"]) & (fraction >= protocol["min_contradiction_fraction"]))
        adjusted = candidates.adjacency - protocol["soft_penalty"] * fraction * keep
        orders[arm] = output_order(candidates.xyz, candidates.material_score, adjusted)
        eligible[arm] = int(keep.sum())
    orders["adjacency"] = output_order(candidates.xyz, candidates.material_score, candidates.adjacency)
    return orders, eligible


@torch.inference_mode()
def stage(args):
    start = perf_counter()
    torch.set_num_threads(1)
    protocol, sky_protocol = read(PROTOCOL_PATH), read(SKY_PROTOCOL_PATH)
    artifacts = pinned_artifacts(args.prior, args.cohort, args.camera_run)
    if args.transfer is None:
        fixed = frozen_entries(args.prior, args.cohort)
        cache, parents = args.prior / "charts", args.prior / "builds" / MULTIPLIER
        known = DEFAULT_OUT
        known_receipt = {row["id"]: row for row in read(known / "source-receipt.json")["frames"]}
    else:
        entries, cached, panel_sha, cache_sha = transfer_entries(args.transfer)
        fixed = [(row["id"], row["files"]["rgb.png"], cached[row["id"]]) for row in entries]
        cache, parents = args.transfer / "charts", args.transfer / "builds" / "multiplier"
        known = DEFAULT_OUT / "angle"
        known_receipt = {row["id"]: row for row in read(known / "source-receipt.json")["frames"]}
    frozen = load_source_model(args.camera_run)
    intrinsic = np.asarray(frozen[2]["intrinsic"])
    arms = ("adjacency", "depth_soft", *sky_protocol["arms"])
    for arm in (*arms, "evidence"):
        (args.out / arm).mkdir(parents=True, exist_ok=False)
    rows = []
    for name, rgb_sha, cached in fixed:
        rgb = args.root / "frames" / name / "rgb.png"
        parent, centers, confidence, valid, _, rotation, rays, chart = replay(
            rgb, rgb_sha, cached, cache, frozen)
        parent_sha, _ = verify_replay(parents / f"{name}.json", parent)
        candidates = candidate_ranks(parent, centers, confidence, valid)
        clear, aperture = clear_sky(rgb, valid, sky_protocol)
        orders, eligible = sky_ranks(candidates, centers, rotation, intrinsic, rays, clear, aperture, protocol)
        hashes = {}
        for arm in arms:
            path = args.out / arm / f"{name}.json"
            path.write_bytes(serialize(subset(parent, orders[arm], candidates.budget)))
            hashes[arm] = digest(path)
            if arm in ("adjacency", "depth_soft"):
                expected = known_receipt[name]["arms"][arm]
                expected = expected["sha256"] if isinstance(expected, dict) else expected
                if hashes[arm] != expected or hashes[arm] != digest(known / arm / path.name):
                    raise ValueError(f"Depth or adjacency control failed byte parity for {name}")
        row = dict(id=name, rgb_sha256=rgb_sha, parent_sha256=parent_sha, chart=chart, eligible_counts=eligible,
                   sky_patches=int(clear.sum()), interior_sky_patches=int(aperture.sum()))
        if args.transfer is None:
            evidence_path = args.out / "evidence" / f"{name}.npz"
            parent_evidence = known / "evidence" / evidence_path.name
            evidence_path.write_bytes(parent_evidence.read_bytes())
            row.update(evidence_sha256=digest(evidence_path), candidates=len(candidates.xyz), budget=candidates.budget,
                       arms={arm: dict(sha256=sha, outputs=candidates.budget) for arm, sha in hashes.items()})
        else:
            row.update(outputs=candidates.budget, arms=hashes)
        rows.append(row)
        print(f"Staged {len(rows)}/{len(fixed)} {name}", flush=True)
    receipt = dict(complete=len(rows) == len(fixed), frames=rows, arms=arms, protocol=protocol,
                   protocol_sha256=digest(PROTOCOL_PATH), sky_protocol=sky_protocol,
                   sky_protocol_sha256=digest(SKY_PROTOCOL_PATH), input_artifacts=artifacts,
                   code_sha256=digest(Path(__file__)), projection_code_sha256=digest(Path(ray_windows.__code__.co_filename)),
                   seconds=perf_counter() - start, device="cpu", command=[sys.executable, *sys.argv])
    if args.transfer is not None:
        receipt.update(panel_sha256=panel_sha, cache_sha256=cache_sha)
    write(args.out / "source-receipt.json", receipt)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name, default in (("root", DATASET_ROOT), ("prior", PREVIOUS_RUN), ("cohort", COHORT),
                          ("camera-run", CAMERA_RUN), ("transfer", None), ("out", None)):
        parser.add_argument("--" + name, type=Path, default=default, required=name == "out")
    stage(parser.parse_args())


if __name__ == "__main__":
    main()
