"""Replay the frozen V1 camera, adjacency and two material policies using RGB only."""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from time import perf_counter, sleep

import numpy as np
from PIL import Image
import torch


WORKSPACE = Path(__file__).resolve().parents[4]
HYBRID = WORKSPACE / "unrenderer-worktrees/combined-material-cues"
sys.path[:0] = [str(HYBRID), str(HYBRID / "src"),
                str(HYBRID / "experiments/product-pattern-and-openings")]

from cuda_replay_probe import TransferBoundary, identity
from material_combined_cues import matched_ids, ranked_rows
from material_multiface import candidate_faces, signed_face_mask
from material_rank import LOCAL, PatternAtlas
from material_track import check, rank_frame, read, sample_chart_cells, write
from neighbor_filter import load_source_model, patch_candidates, replay, filtered_builds
from training.dataset import digest


ARCHIVE_REVISION = "cf6eaaf"
PINNED_CAMERA_FILES = {
    "baseline.pt": "be56fc5b7698c44c0f3e5329cb382dc513f45aa1ae8be92c106bfdb1a9709810",
    "camera.pt": "64794783a96493ebab27b5a8f170bc9615778e5cdd2b9c92ac099f6da2578c54",
    "calibrated-depth.json": "83df5b031a6940fbada27cf967ee63170b94f710977cdb665e1ca99d71981c33",
}
CAMERA = WORKSPACE / "unrenderer-worktrees/camera-relative/runs/camera-pilot"
ATLAS = WORKSPACE / "workspace/artifacts/reconstruction-fixtures/floating-front-100-v1-java26.3/atlas"
ARMS = ("multiplier-parent", "extra-faces", "extra-faces-gray-guard", "same-crop-broad-atlas")
NO_FOREGROUND = "No valid baseline foreground for depth calibration: "


class MaterialsBoundary(TransferBoundary):
    def __call__(self, tensor):
        predictions = super().__call__(tensor)
        self.logits = predictions[0][0]
        return predictions


def load(device):
    for key, expected in PINNED_CAMERA_FILES.items():
        check(CAMERA / key, expected)
    model, reader, saved, rays, calibration = load_source_model(CAMERA)
    return MaterialsBoundary(model, device), TransferBoundary(reader, device), saved, rays, calibration


def stage_geometry(rgb, rgb_hash, cached, chart_cache, state):
    try:
        parent, centers, confidence, valid, normals, rotation, rays, charts = replay(
            rgb, rgb_hash, cached, chart_cache, state)
    except ValueError as exc:
        if str(exc) != NO_FOREGROUND + str(rgb):
            raise
        empty = dict(version=1, evidence_size=state[2]["size"], blocks=[])
        return empty, empty, None, dict(failure="no valid foreground", budget=0)
    selected, budget, _, _ = filtered_builds(parent, centers, confidence, valid, normals, rotation, rays, rgb)
    return parent, selected["adjacency"][0], (centers, confidence, valid, normals, rotation, rays), dict(
        charts, budget=budget)


def crop_names(rank):
    return (*matched_ids(rank), rank["matches"]["open"]["pattern_then_chroma"]["top"][0])


def alternate_choices(atlas, roster, parent_xyz, source, packet, surfaces, image):
    centers, confidence, valid, normals, rotation, rays = source
    parent_xyz = np.asarray(parent_xyz)
    parent_indices = {tuple(xyz): i for i, xyz in enumerate(parent_xyz)}
    votes, _ = patch_candidates(centers, confidence, valid, parent_xyz)
    signs, reliable = signed_face_mask(normals, rotation, rays)
    requested, keys = candidate_faces(votes, signs, reliable, parent_indices, roster)
    if not requested:
        return {}
    rgb = np.asarray(image, dtype=np.float32)/255
    chart_ids, cells = sample_chart_cells(packet, surfaces, rgb, requested, normals)
    by_block = defaultdict(dict)
    memo = {}
    for request, ordinal, chart in zip(requested, keys, chart_ids, strict=True):
        if chart is None:
            continue
        index, face, support = ordinal
        if chart not in memo:
            points, keep, _, _ = cells[chart]
            ranked = []
            for mask in (keep, keep & LOCAL):
                x, y = points[mask].T
                samples = rgb[y, x]
                ranked.append(crop_names(atlas.ranks(samples, samples, mask)))
            memo[chart] = tuple(ranked)
        whole, local = memo[chart]
        if whole[0] == local[0] and (chart not in by_block[index] or by_block[index][chart][0] < support):
            by_block[index][chart] = (support, face, whole, request["evidence_xy"])
    chosen = {}
    for index, candidates in by_block.items():
        _, _, options, point = min(candidates.values(), key=lambda row: (-row[0], row[1], row[2][0], row[3]))
        chosen[index] = options, point
    return chosen


def stage_material(rgb, parent, adjacency, fields, charts, cached, atlas, logits, vocabulary):
    if not adjacency["blocks"]:
        return {arm: adjacency for arm in ARMS[1:]}, [], Counter()
    packet_path = charts / cached["id"] / "charts.json"
    packet = read(packet_path)
    surface_path = packet_path.parent / "source-handoff/surfaces.json"
    check(surface_path, packet["surfaces_sha256"])
    surfaces = {plane["id"]: plane["support"] for plane in read(surface_path)["planes"]}
    with Image.open(rgb) as opened:
        image = opened.convert("RGB")
    probabilities = logits.softmax(0)[1:].permute(1, 2, 0).contiguous().numpy()
    roster = adjacency["blocks"]
    ranks, _, _, _ = rank_frame(image, roster, fields[3], packet, surfaces, atlas, probabilities, vocabulary)
    alternates = alternate_choices(atlas, roster, [row["xyz"] for row in parent["blocks"]],
                                   fields, packet, surfaces, image)
    first, second, broad, witnesses = [], [], [], []
    counts = Counter()
    for index, (block, rank) in enumerate(zip(roster, ranks, strict=True)):
        chart = rank.get("chart")
        alternate = None
        if chart:
            names = crop_names(chart["full"])
            source = "original"
        elif index in alternates:
            names, alternate = alternates[index]
            source = "alternate"
        else:
            fallback = rank["legacy"]["rgb_closed"][0]
            names = (fallback, fallback, "none", rank["legacy"]["rgb_open"][0])
            source = "none"
        exact, guard, contrast, open_name = names
        counts[source] += 1
        counts[f"{source}/{contrast}"] += 1
        counts[f"{source}/guard_changed"] += exact != guard
        counts[f"{source}/broad_changed"] += exact != open_name
        first.append(dict(block, block_id=exact))
        second.append(dict(block, block_id=guard))
        broad.append(dict(block, block_id=open_name))
        witnesses.append(dict(xyz=list(block["xyz"]), evidence_xy=block["evidence_xy"],
                              alternate_evidence=alternate, branch=source, contrast=contrast))
    return {arm: dict(adjacency, blocks=blocks)
            for arm, blocks in zip(ARMS[1:], (first, second, broad), strict=True)}, witnesses, counts


def json_output(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(value, separators=(",", ":"), allow_nan=False).encode()
    pending = path.with_suffix(".partial")
    pending.write_bytes(data)
    pending.replace(path)
    return hashlib.sha256(data).hexdigest()


def source_frame(root, row, cache, cached, state, atlas):
    rgb_hash = row["files"]["rgb.png"]
    rgb = root / "frames" / row["id"] / "rgb.png"
    start = perf_counter()
    parent, adjacency, fields, geometry = stage_geometry(rgb, rgb_hash, cached, cache, state)
    geometry_seconds = perf_counter() - start
    materials, points, counts = stage_material(rgb, parent, adjacency, fields, cache, cached, atlas,
                                               state[0].logits, state[2]["materials"])
    return {ARMS[0]: parent, **materials}, points, dict(geometry=geometry, crops=counts,
                                                       geometry_seconds=geometry_seconds,
                                                       seconds=perf_counter()-start)


def archived_control():
    """One product row checks this adapter against the archived decoded decisions."""
    archived = WORKSPACE / "unrenderer/runs"
    charts = archived / "product-camera-texture-36/charts"
    old = archived / "combined-material-cues/product"
    name = "columned-porch-01-v1-p0-near-frontal-noon"
    row = next(item for item in read(archived / "product-camera-texture-36/panel.json")["frames"]
               if item["id"] == name)
    cached = next(item for item in read(charts / "receipt.json")["frames"] if item["id"] == name)
    expected = next(item for item in read(old / "source-receipt.json")["frames"] if item["id"] == name)
    return Path("D:/MinecraftDatasets/visible-block-training-v1"), row, charts, cached, old, expected


def verify_archive(state, atlas, device):
    root, row, charts, cached, expected_dir, expected_row = archived_control()
    wrapped, witnesses, _ = source_frame(root, row, charts, cached, state, atlas)
    expected = ranked_rows(expected_dir / f"{row['id']}.json.gz", expected_row["predictions_sha256"])
    expected_parent = read(charts.parent / "builds/wide_multiplier" / f"{row['id']}.json")
    if identity(wrapped[ARMS[0]]) != identity(expected_parent):
        raise ValueError("Archived multiplier coordinates, IDs, or evidence differ")
    for simple, guard, proof, archived in zip(wrapped[ARMS[1]]["blocks"], wrapped[ARMS[2]]["blocks"],
                                               witnesses, expected, strict=True):
        names = (simple["block_id"], guard["block_id"])
        differences = {key: (proof[key], archived[key]) for key in proof if proof[key] != archived[key]}
        if names != tuple(archived["ranks"][-2:]) or differences:
            raise ValueError(f"Archived material decisions differ at {proof['xyz']}: "
                             f"{names} vs {archived['ranks'][-2:]}; evidence {differences}")
    return dict(id=row["id"], device=device, parent_exact=True, decisions_exact=True, candidates=len(expected))


def ready_rows(cache, entries):
    """Process source evidence as soon as its atomic frame receipt appears."""
    wait_until = perf_counter() + 2400
    pending = dict(entries)
    while pending:
        for name in tuple(pending):
            path = cache / "verified" / f"{name}.json"
            if path.is_file():
                record = read(path)
                if record["id"] != name:
                    raise ValueError(f"Cached frame receipt changed identity: {name}")
                del pending[name]
                wait_until = perf_counter() + 2400
                yield record
        if pending:
            if perf_counter() > wait_until:
                raise TimeoutError(f"No chart receipts arrived for the remaining {len(pending)} images")
            sleep(2)


def checked_chart_receipt(path, panel, expected_count, smoke):
    proof = read(path)
    if (proof["label_access"] or proof["snapshot_sha256"] != digest(panel)
            or proof["complete"] == smoke or len(proof["frames"]) != expected_count):
        raise ValueError("The source chart receipt and RGB panel disagree")
    return proof


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--stream", action="store_true", help="Consume each completed chart cache while the cache job runs")
    args = parser.parse_args()
    if args.smoke and args.stream:
        parser.error("Use the completed three-image receipt for the source smoke")
    torch.set_num_threads(1)
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")
    rev = subprocess.check_output(["git", "-C", str(HYBRID), "rev-parse", "HEAD"], text=True).strip()
    if not rev.startswith(ARCHIVE_REVISION):
        raise ValueError(f"Unexpected saved hybrid worktree revision: {rev}")
    start = perf_counter()
    panel_path = args.run / "panel.json"
    entries = {row["id"]: row for row in read(panel_path)["frames"]}
    cache = args.run / "charts"
    cache_path = cache / ("smoke-receipt.json" if args.smoke else "receipt.json")
    frame_count = 3 if args.smoke else len(entries)
    rows = (ready_rows(cache, entries) if args.stream
            else checked_chart_receipt(cache_path, panel_path, frame_count, args.smoke)["frames"])
    state = load(args.device)
    atlas = PatternAtlas(ATLAS, set(state[2]["materials"]))
    archived = verify_archive(state, atlas, args.device)
    cpu = load("cpu") if args.smoke and args.device == "cuda" else None
    dest = args.run / ("source-smoke-broad" if args.smoke else "source")
    dest.mkdir(exist_ok=False)
    records, consumed = [], {}
    for row in rows:
        name = row["id"]
        if name in consumed:
            raise ValueError(f"Duplicate chart-cache receipt: {name}")
        consumed[name] = row
        entry = entries[name]
        builds, points, meta = source_frame(args.root, entry, cache, row, state, atlas)
        parity = None
        if cpu:
            cpu_builds, cpu_points, _ = source_frame(args.root, entry, cache, row, cpu, atlas)
            parity = all(identity(builds[arm]) == identity(cpu_builds[arm]) for arm in ARMS) and points == cpu_points
            if not parity:
                raise ValueError(f"CPU/CUDA placement and material parity failed for {name}")
        hashes = {}
        for arm, build in builds.items():
            hashes[arm] = json_output(dest / arm / f"{name}.json", build)
        evidence_sha = json_output(dest / "witnesses" / f"{name}.json", points)
        records.append(dict(id=name, builds=hashes, evidence_sha256=evidence_sha,
                            rgb_sha256=row["rgb_sha256"], cpu_cuda_same=parity, **meta))
        print(f"{len(records)}/{frame_count} {name}: {len(builds[ARMS[0]]['blocks'])} -> "
              f"{len(builds[ARMS[1]]['blocks'])} blocks, {dict(meta['crops'])}", flush=True)
    if args.stream and not cache_path.exists():
        for _ in range(30):
            sleep(1)
            if cache_path.exists():
                break
    frozen = checked_chart_receipt(cache_path, panel_path, frame_count, args.smoke)
    if consumed != {row["id"]: row for row in frozen["frames"]}:
        raise ValueError("The final chart cache does not match the streamed source inputs")
    ordering = {name: index for index, name in enumerate(entries)}
    records.sort(key=lambda row: ordering[row["id"]])
    write(dest / "receipt.json", dict(
        complete=not args.smoke, label_access=False, frames=records, archived_parity=archived,
        seconds=perf_counter()-start, code_revision=rev, code_sha256=digest(Path(__file__)),
        model_hashes=PINNED_CAMERA_FILES, material_catalog=state[2]["materials"],
        broad_catalog=sorted(atlas.base.support["atlas_open"]),
        broad_policy=("Same originally accepted crop positions and evidence as extra-faces arm. "
                      "Open retrieval beam with pattern/chroma on chart crops and open RGB patch fallback."),
        atlas=atlas.base.receipt, atlas_assets=atlas.assets, source_chart_sha256=digest(cache_path),
        rgb_panel_sha256=digest(panel_path), device=args.device, torch=str(torch.__version__), tf32=False,
        network_forward_seconds=sum(boundary.network_seconds for boundary in state[:2]),
        network_boundary_seconds=sum(boundary.boundary_seconds for boundary in state[:2]),
        gpu=torch.cuda.get_device_name() if args.device == "cuda" else None,
    ))


if __name__ == "__main__":
    main()
