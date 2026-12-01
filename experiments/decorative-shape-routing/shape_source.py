"""Replay frozen camera geometry and compare three source-only atlas policies."""

import argparse
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import numpy as np
from PIL import Image, __version__ as pillow_version
import torch

from evaluation.calibrated_depth_pilot import (
    BASELINE_SHA256, CAMERA_SHA256, DEVELOPMENT_SHA256, V1_MODEL_SHA256,
    invert, load_depth, substitute_depth,
)
from evaluation.calibrated_depth_support import CALIBRATION_SHA256
from evaluation.secondary_depth_check import SECONDARY_SHA256
from training.dataset import digest
from unrenderer.camera_relative import PATCH_SIZE, build_from_centers, predict_maps
from unrenderer.native import native_rgb
from shape_cue import (
    ARMS, BACKGROUND_CONFIDENCE, FOREGROUND_CONFIDENCE, GRID, HARD_STRENGTH,
    MIN_ATLAS_SUPPORT, classify, face_samples, face_strength, rank,
)

REPO = Path(__file__).resolve().parents[2]
PRIOR = REPO / "experiments/product-pattern-and-openings"
sys.path.insert(0, str(PRIOR))
from material_face_bank import FaceBank
from material_multiface import load_source_model, patch_candidates
from material_rank import FULL, PatternAtlas
from material_track import check, read, write
from neighbor_filter import axis_neighbors


MANIFESTS = {
    "development": (DEVELOPMENT_SHA256, "train"),
    "secondary": (SECONDARY_SHA256, "validation"),
}
SHAPE_KEYS = {"full_cube": "full", "nonfull": "partial", "mixed": "mixed", "unknown": "unknown"}


def manifest(role):
    path = REPO / f"datasets/camera-relative/{role}.json"
    expected, split = MANIFESTS[role]
    check(path, expected)
    contents = read(path)
    entries = contents["frames"]
    if contents["producer_split"] != split or len(entries) != 16 or len({r["id"] for r in entries}) != 16:
        raise ValueError("Unexpected matched cohort")
    if any(Path(entry["id"]).name != entry["id"] for entry in entries):
        raise ValueError("Invalid frame ID")
    return entries, split


def catalog(inventory_path):
    inventory = read(inventory_path)
    classes = {}
    for key, names in inventory["by_model_shape"].items():
        mapped, shape = key.split("/")
        if mapped != "mapped":
            continue
        for name in names:
            if name in classes:
                raise ValueError(f"Duplicate shape inventory classification for {name}")
            classes[name] = SHAPE_KEYS[shape]
    if len(classes) != inventory["mapped_atlas_ids"] or len(classes) != 1191:
        raise ValueError("Expected the full 1,191-ID mapped inventory")
    return inventory["atlas_sha256"], classes


def source_inputs(args, entry, split, secondary):
    name = entry["id"]
    folder = args.root / "frames" / name
    shot = folder / "rgb.png"
    check(folder / "frame.json", entry["frame_sha256"])
    header = read(folder / "frame.json")
    if (header["id"], header["family"], header["split"]) != (name, entry["family"], split):
        raise ValueError(f"Manifest identity changed for {name}")
    shot_hash = check(shot, header["files"]["rgb.png"])
    if secondary:
        row = secondary[name]
        path = args.camera_run / "source-depth-secondary" / f"{name}.npz"
        depth_hash = row["depth_sha256"]
    else:
        folder = args.camera_run / "v1-full" / name / "build/fields"
        row = read(folder / "receipt.json")
        if row["model_sha256"]["depth"] != V1_MODEL_SHA256:
            raise ValueError(f"Unexpected depth checkpoint for {name}")
        path = folder / "depth.npz"
        depth_hash = row["fields_sha256"]["depth"]
    if row.get("rgb_sha256", row.get("source_sha256")) != shot_hash:
        raise ValueError(f"Depth field does not replay this RGB for {name}")
    return shot, shot_hash, load_depth(path, depth_hash), depth_hash


def kept_roster(parent, coordinates, support):
    pairs = axis_neighbors(coordinates)
    degree = np.bincount(pairs.ravel(), minlength=len(coordinates))
    score = np.log2(1 + support) + 1.8 * degree / 6
    confidence = [block["material_score"] for block in parent["blocks"]]
    x, y, z = coordinates.T
    chosen = np.lexsort((z, y, x, -np.asarray(confidence), -score))[:(4 * len(x) + 4) // 5]
    return np.sort(chosen)


def crop_and_cue(world, keep, rotation, intrinsic, votes, ids, foreground_prob, rgb):
    crops = {}
    signals = defaultdict(list)
    keys = defaultdict(list)
    width, height = rgb.shape[1], rgb.shape[0]
    for axis in range(3):
        points, usable = face_samples(world, rotation, intrinsic, axis)
        for j in np.flatnonzero(usable):
            xy = points[j]
            inside = ((xy >= 0) & (xy < [width, height])).all(axis=1)
            sample = np.zeros((len(xy), 2), dtype=np.int16)
            sample[inside] = np.floor(xy[inside]).astype(np.int16)
            px, py = (sample // PATCH_SIZE).T
            own = inside & (votes[py, px] == keep[j])
            if own.sum() < MIN_ATLAS_SUPPORT:
                continue
            # Group image samples by the existing RGB-only candidate votes. Do not promote
            # another block's sample or a missing vote to evidence of background.
            foreground = own & (foreground_prob[py, px] >= FOREGROUND_CONFIDENCE)
            background = inside & (ids[py, px] == 0) & (
                1 - foreground_prob[py, px] >= BACKGROUND_CONFIDENCE)
            keys[j].append((int(j), axis))
            crops[int(j), axis] = (sample, own, None, None)
            # More than one sample can land in a native patch. Require actual patch support
            # from several distinct model observations before treating a crop as diagnostic.
            if (inside.all() and len(np.unique(sample[foreground] // PATCH_SIZE, axis=0)) >= 6
                    and (not background.any()
                         or len(np.unique(sample[background] // PATCH_SIZE, axis=0)) >= 6)):
                signals[j].append(face_strength(foreground, background))
    return crops, keys, signals


def add_fallback(image, roster, crops, keys):
    """Preserve every fixed candidate using RGB around its original winning patch."""
    from evaluation.material_atlas_swap import CROP_SIZE

    for index, block in enumerate(roster):
        if keys[index]:
            continue
        cx, cy = (PATCH_SIZE * coordinate + PATCH_SIZE // 2 for coordinate in block["evidence_xy"])
        radius = CROP_SIZE // 2
        x0, y0 = max(0, cx - radius), max(0, cy - radius)
        x1, y1 = min(image.width, cx + radius), min(image.height, cy + radius)
        # At least 12 samples per dimension are not available at an image edge.
        # The same pixel-center resampling works for every fallback location.
        xx = x0 + np.floor((np.arange(GRID) + .5) * (x1 - x0) / GRID).astype(int)
        yy = y0 + np.floor((np.arange(GRID) + .5) * (y1 - y0) / GRID).astype(int)
        x, y = np.meshgrid(xx, yy)
        key = (index, -1)
        crops[key] = (np.stack((x.ravel(), y.ravel()), axis=-1), FULL, None, None)
        keys[index].append(key)


@torch.inference_mode()
def source_frame(args, entry, split, secondary, model, bank, shapes):
    start = perf_counter()
    image_path, rgb_hash, raw_depth, depth_hash = source_inputs(args, entry, split, secondary)
    baseline, reader, saved, rays, calibration = model
    # Use the exact prior calibrated-depth geometry and retain the background
    # probability from the same logits for the independent silhouette cue.
    probabilities = baseline(native_rgb(image_path)[None])[0][0].softmax(0)
    confidence, ids = (tensor.numpy() for tensor in probabilities.max(0))
    foreground_prob = 1 - probabilities[0].numpy()
    maps = predict_maps(image_path, reader, saved)
    frame_votes = maps["votes"]
    learned = frame_votes[..., 2].astype(np.float64)
    valid = (ids > 0) & np.isfinite(confidence) & np.isfinite(frame_votes).all(axis=-1) & (learned > 0)
    ray = rays + frame_votes[..., :2] / np.where(valid, learned, 1)[..., None]
    rotation = maps["rotation"]
    calibrated, _ = substitute_depth(raw_depth, learned, valid, calibration)
    centers = invert(ray, calibrated["v1_global_affine"], rotation)
    if not np.array_equal(valid, (ids > 0) & np.isfinite(confidence) & np.isfinite(centers).all(-1)):
        raise ValueError("Depth replay changed the native foreground")
    parent = build_from_centers(centers, ids, confidence, saved["materials"])
    coordinates = np.asarray([block["xyz"] for block in parent["blocks"]])
    votes, support = patch_candidates(centers, confidence, valid, coordinates)
    keep = kept_roster(parent, coordinates, support)
    anchor = centers[valid][confidence[valid].argmax()]
    roster = [parent["blocks"][i] for i in keep]
    with Image.open(image_path) as image:
        rgb = np.asarray(image.convert("RGB"), dtype=np.float32) / 255
        crops, keys, signals = crop_and_cue(anchor + coordinates[keep], keep, rotation,
                                           np.asarray(saved["intrinsic"]), votes, ids, foreground_prob, rgb)
        add_fallback(image, roster, crops, keys)
    scores = bank.score_crops(crops, rgb)
    output = args.out / f"{entry['id']}.json.gz"
    counts = Counter()
    with gzip.open(output, "wt", encoding="utf-8", compresslevel=3) as stream:
        for j, block in enumerate(roster):
            evidence = keys[j]
            face_count = sum(axis >= 0 for _, axis in evidence)
            cue, strength, full, partial = classify(signals[j])
            all_costs = bank.face_costs(np.asarray([scores[key][2] for key in evidence])).mean(0)
            winners, excluded, ties = rank(all_costs, shapes, cue, strength)
            anchors = [np.unique(crops[key][0][crops[key][1]] // PATCH_SIZE, axis=0).tolist()
                       for key in evidence if key[1] >= 0]
            row = dict(**block, projected_crops=face_count, diagnostic_crops=len(signals[j]),
                       cue=cue, strength=strength, full_strength=full, partial_strength=partial,
                       hard_excludes=excluded, predictions=[bank.names[i] for i in winners],
                       top_ties=[[bank.names[i] for i in tied] for tied in ties], projected_anchors=anchors)
            counts[f"crop/{face_count}"] += 1
            counts[f"cue/{cue}"] += 1
            counts[f"hard_excludes/{excluded}"] += excluded is not None
            for arm, tied in zip(ARMS, ties, strict=True):
                counts[f"{arm}/top_ties"] += len(tied) > 1
            stream.write(json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n")
    return dict(id=entry["id"], rgb_sha256=rgb_hash, depth_sha256=depth_hash, budgets=dict(
        before=len(coordinates), fixed=len(roster)), evidence_size=parent["evidence_size"],
        predictions_sha256=digest(output), counts=counts, seconds=perf_counter() - start)


def source(args):
    start = perf_counter()
    torch.set_num_threads(1)
    if args.device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA requested and unavailable")
    entries, split = manifest(args.role)
    other = "development" if args.role == "secondary" else "secondary"
    if {r["family"] for r in entries} & {r["family"] for r in manifest(other)[0]}:
        raise ValueError("The two panels must be disjoint by family")
    secondary, depth_cache_sha = {}, None
    if args.role == "secondary":
        depth_cache = args.camera_run / "source-depth-secondary/receipt.json"
        cache = read(depth_cache)
        if (cache["snapshot_sha256"], cache["model_sha256"]) != (SECONDARY_SHA256, V1_MODEL_SHA256):
            raise ValueError("Unexpected secondary depth cache")
        secondary = {r["id"]: r for r in cache["frames"]}
        if secondary.keys() != {row["id"] for row in entries}:
            raise ValueError("Secondary cache and snapshot have different memberships")
        depth_cache_sha = digest(depth_cache)
    camera = {name: check(args.camera_run / name, sha) for name, sha in (
        ("baseline.pt", BASELINE_SHA256), ("camera.pt", CAMERA_SHA256),
        ("calibrated-depth.json", CALIBRATION_SHA256))}
    model = load_source_model(args.camera_run)
    expected, classes = catalog(args.inventory)
    atlas = PatternAtlas(args.atlas, model[2]["materials"])
    if atlas.base.receipt != expected:
        raise ValueError("Inventory and source atlas differ")
    client_sha = check(args.client, expected["client_sha256"])
    bank = FaceBank(atlas, args.client, args.device)
    if set(bank.names) != classes.keys():
        raise ValueError("Source ranking must admit all 1,191 mapped block IDs")
    shapes = np.asarray([classes[name] for name in bank.names])
    args.out.mkdir(parents=True, exist_ok=False)
    rows = []
    for entry in entries[:args.prefix]:
        row = source_frame(args, entry, split, secondary, model, bank, shapes)
        rows.append(row)
        print(f"{len(rows)}/{len(entries)} {entry['id']} {row['counts']} {row['seconds']:.2f}s", flush=True)
    code_paths = [Path(__file__), Path(__file__).with_name("shape_cue.py")]
    code_paths += [PRIOR / name for name in ("material_face_bank.py", "material_rank.py", "material_track.py")]
    code_paths += [REPO / "experiments/product-neighbor-filter/neighbor_filter.py",
                   REPO / "evaluation/calibrated_depth_pilot.py",
                   REPO / "src/unrenderer/camera_relative.py"]
    revision = subprocess.check_output(["git", "-C", str(REPO), "rev-parse", "HEAD"], text=True).strip()
    write(args.out / "source-receipt.json", dict(complete=args.prefix is None, label_access=False,
          role=args.role, fold_sha256=MANIFESTS[args.role][0], arms=ARMS, base_commit=revision,
          atlas=expected, catalog_counts=Counter(classes.values()), inventory_sha256=digest(args.inventory),
          geometry="Frozen camera-relative affine depth and 80% adjacency budget",
          material="Shared projected RGB crops from candidate-owned patch votes; unrectified winning-patch fallback",
          camera_sha256=camera, depth_cache_sha256=depth_cache_sha, client_sha256=client_sha,
          parents={str(path.relative_to(REPO)): digest(path) for path in code_paths},
          device=args.device, camera_device="cpu", depth_model_sha256=V1_MODEL_SHA256, runtime=dict(
              python=sys.version, torch=torch.__version__, pillow=pillow_version, numpy=np.__version__,
              cuda_device=torch.cuda.get_device_name() if args.device == "cuda" else None),
          counts=sum((row["counts"] for row in rows), Counter()), seconds=perf_counter() - start, frames=rows))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--role", choices=MANIFESTS, required=True)
    for arg in ("root", "camera-run", "atlas", "client", "out"):
        cli.add_argument("--" + arg, type=Path, required=True)
    cli.add_argument("--inventory", type=Path, default=PRIOR / "material-shape-inventory.json")
    cli.add_argument("--device", choices=("cpu", "cuda"), required=True)
    cli.add_argument("--prefix", type=int, choices=range(1, 16))
    source(cli.parse_args())


if __name__ == "__main__":
    main()
