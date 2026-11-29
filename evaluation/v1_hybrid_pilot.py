"""Audit camera votes added to archived Appearance Grid packs through source-only alignment."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import numpy as np
import torch

import training
from evaluation.calibrated_depth_pilot import (
    BASELINE_SHA256, CAMERA_SHA256, V1_MODEL_SHA256, check_hash, invert, load_depth,
    predicted_fields, score_build, substitute_depth,
)
from evaluation.camera_relative_pilot import (
    ATLAS_RECEIPT, DEVELOPMENT_SHA256, TRAIN_SHA256, cohort, common_checkpoint_settings,
)
from evaluation.material_swap import fingerprint
from evaluation.training_report import summarize
from training.camera_relative import SAMPLE_INDEX
from training.dataset import digest, frame
from unrenderer.camera_relative import (
    PATCH_SAMPLE_CENTER, PATCH_SIZE, build_from_centers, load_reader, patch_rays, world_centers,
)
from unrenderer.native import NativeReader


LEGACY_REVISION = "fb1c5e76d3ac0a51cbe00b277de9b51a19db17e9"
TRAIN_CALIBRATION_SHA256 = "079705e96043b880270224bbe8979adc2e62cf11d7eaad39a08c7539dd1accff"
DEPTH_ARMS = ("learned_depth", "v1_global_affine", "v1_anchored_affine")
MINIMUM_VOTES = (4, 8, 16)
MATCH_RADIUS = 6
MINIMUM_ALIGNMENT_SUPPORT = 4
MINIMUM_ALIGNMENT_MARGIN = 2


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def legacy_tools(legacy, runtime):
    revision = subprocess.check_output(["git", "-C", str(legacy), "rev-parse", "HEAD"], text=True).strip()
    if revision != LEGACY_REVISION:
        raise ValueError("The Appearance Grid source must match the pinned export revision")
    sys.dont_write_bytecode = True
    for path in (runtime / "onnxruntime-1.23.2", runtime / "opencv-4.12.0.88", legacy):
        sys.path.insert(0, str(path))
    training.__path__.append(str(legacy / "training"))
    from benchmark.mobile_surface_evidence import export_support, parent
    from engine.geometry import UNIT, project

    return export_support, parent, UNIT, project


def load_cells(folder, pack_sha, tools):
    export_support, parent, unit, project = tools
    pack = folder / "reconstruction.zip"
    check_hash(pack, pack_sha)
    assembly_path, charts_path = folder / "assembly.json", folder / "oriented-charts.json"
    assembly = read_json(assembly_path)
    charts = read_json(charts_path)["charts"]
    surfaces = {parent(chart["id"]): dict(exports={}, decisions=[]) for chart in charts}
    export_support(surfaces, charts, "v1", dict(assembly, folder=folder))
    cells = [cell for surface in surfaces.values() for cell in surface["exports"]["v1"]["cells"]]
    footprints = []
    for chart in charts:
        if chart["id"] not in assembly["selected_origins"]:
            continue
        uv = {(cell["u"], cell["v"]) for cell in chart["cells"]}
        if "export_uv" in chart:
            uv &= set(map(tuple, chart["export_uv"]))
        if uv:
            # Include every projected export cell, even if the writer deduplicated its XYZ.
            footprints.extend(project(np.asarray(chart["H"]), np.asarray(sorted(uv))[:, None] + unit))
    return cells, footprints, dict(pack=pack_sha, assembly=digest(assembly_path), charts=digest(charts_path))


def chart_center(quad):
    points = np.c_[quad, np.ones(4)]
    center = np.cross(np.cross(points[0], points[2]), np.cross(points[1], points[3]))
    if not np.isfinite(center).all() or abs(center[2]) < 1e-12:
        return None
    return center[:2] / center[2]


def source_footprint(quads, size):
    width, height = size
    inside = np.zeros((height, width), dtype=bool)
    for quad in quads:
        if not np.isfinite(quad).all():
            raise ValueError("Expected finite source chart projection")
        lo = np.maximum(0, np.ceil((quad.min(0) - PATCH_SAMPLE_CENTER) / PATCH_SIZE)).astype(int)
        hi = np.minimum((width - 1, height - 1),
                        np.floor((quad.max(0) - PATCH_SAMPLE_CENTER) / PATCH_SIZE)).astype(int)
        x0, y0 = lo
        x1, y1 = hi
        if x1 < x0 or y1 < y0:
            continue
        ys, xs = np.mgrid[y0:y1 + 1, x0:x1 + 1]
        points = np.stack((xs, ys), axis=-1) * PATCH_SIZE + PATCH_SAMPLE_CENTER
        starts = np.asarray(quad)
        edges = np.roll(starts, -1, axis=0) - starts
        ray = points[..., None, :] - starts
        cross = edges[:, 0] * ray[..., 1] - edges[:, 1] * ray[..., 0]
        inside[y0:y1 + 1, x0:x1 + 1] |= ((cross >= -1e-8).all(-1) | (cross <= 1e-8).all(-1))
    return inside


def winner_support(build, centers, ids, confidence):
    valid = (ids > 0) & np.isfinite(confidence) & np.isfinite(centers).all(-1)
    samples = centers[valid]
    if not len(samples):
        return {}
    anchor = samples[confidence[valid].argmax()]
    points = np.rint(samples - anchor).astype(np.int64)
    coords, weights = np.unique(points, axis=0, return_counts=True)
    support = {tuple(coordinates): int(weight) for coordinates, weight in zip(coords.tolist(), weights)}
    if support.keys() != {block["xyz"] for block in build["blocks"]}:
        raise ValueError("Support counting disagrees with ordinary native decoding")
    return support


def rotate(point, turn):
    x, y, z = point
    return ((x, y, z), (-z, y, x), (-x, y, -z), (z, y, -x))[turn]


def translate(point, shift):
    return tuple(a + b for a, b in zip(point, shift, strict=True))


def nearest_pairs(cells, blocks):
    if not blocks:
        return []
    winner_pixels = np.asarray([block["evidence_xy"] for block in blocks]) * PATCH_SIZE + PATCH_SAMPLE_CENTER
    pairs = []
    for cell_index, cell in enumerate(cells):
        center = chart_center(cell["quad"])
        if center is None:
            continue
        distances = ((winner_pixels - center) ** 2).sum(-1)
        nearest = int(distances.argmin())
        if distances[nearest] <= MATCH_RADIUS ** 2:
            pairs.append((cell_index, nearest))
    return pairs


def source_alignment(cells, blocks):
    pairs = nearest_pairs(cells, blocks)
    hypotheses = defaultdict(list)
    for turn in range(4):
        for cell_index, winner_index in pairs:
            a = cells[cell_index]["xyz"]
            b = rotate(blocks[winner_index]["xyz"], turn)
            shift = tuple(x - y for x, y in zip(a, b, strict=True))
            hypotheses[turn, shift].append((cell_index, winner_index))
    if not hypotheses:
        return dict(accepted=False, correspondence_count=0, support=0, next_support=0,
                    noncollinear=False, turn=None, translation=None), []
    ranked = sorted(hypotheses, key=lambda key: (-len(hypotheses[key]), key))
    turn, shift = ranked[0]
    inliers = hypotheses[turn, shift]
    support = len(inliers)
    next_support = len(hypotheses[ranked[1]]) if len(ranked) > 1 else 0
    points = np.asarray([cells[cell_index]["xyz"] for cell_index, _ in inliers])
    noncollinear = support >= 3 and bool(np.linalg.matrix_rank(points - points[0]) >= 2)
    accepted = (support >= MINIMUM_ALIGNMENT_SUPPORT and support - next_support >= MINIMUM_ALIGNMENT_MARGIN
                and noncollinear)
    return dict(accepted=accepted, correspondence_count=len(pairs), support=support,
                next_support=next_support, noncollinear=noncollinear, turn=turn, translation=shift), inliers


def proposed_additions(blocks, support, footprint, reserved, turn, shift, minimum_votes):
    if turn is None:
        return {}, dict(vote_supported=0, outside_v1_footprint=0, colliding_v1_voxels=0)
    additions = {}
    eligible = outside = collisions = 0
    for block in blocks:
        if support[block["xyz"]] < minimum_votes:
            continue
        eligible += 1
        x, y = block["evidence_xy"]
        if footprint[y, x]:
            continue
        outside += 1
        placed = translate(rotate(block["xyz"], turn), shift)
        if placed in reserved:
            collisions += 1
            continue
        additions[placed] = block
    return additions, dict(vote_supported=eligible, outside_v1_footprint=outside, colliding_v1_voxels=collisions)


def owner_at(owners, visible, x, y):
    if not (0 <= x < owners.shape[1] and 0 <= y < owners.shape[0]):
        return None
    block = visible.get(int(owners[y, x]))
    return tuple(block["xyz_world"]) if block else None


def block_owner(block, owners, visible):
    x, y = block["evidence_xy"]
    return owner_at(owners, visible, x * PATCH_SIZE + SAMPLE_INDEX, y * PATCH_SIZE + SAMPLE_INDEX)


def cell_owner(cell, owners, visible):
    center = chart_center(cell["quad"])
    return None if center is None else owner_at(owners, visible, *np.floor(center).astype(int))


def audit_agreements(inliers, cells, blocks, owners, visible, registration, truth):
    counts = Counter(same_photographed_owner=0, same_owner_at_correct_coordinate=0,
                     same_owner_at_wrong_coordinate=0, different_photographed_owners=0,
                     missing_photographed_owner=0, v1_chart_center_at_correct_coordinate=0,
                     native_winner_at_correct_coordinate=0, shared_coordinate_hit=0)
    for cell_index, block_index in inliers:
        cell = cells[cell_index]
        point = translate(cell["xyz"], registration)
        v1_owner = cell_owner(cell, owners, visible)
        native_owner = block_owner(blocks[block_index], owners, visible)
        counts["shared_coordinate_hit"] += point in truth
        counts["v1_chart_center_at_correct_coordinate"] += v1_owner == point
        counts["native_winner_at_correct_coordinate"] += native_owner == point
        if None in (v1_owner, native_owner):
            counts["missing_photographed_owner"] += 1
        elif v1_owner != native_owner:
            counts["different_photographed_owners"] += 1
        else:
            counts["same_photographed_owner"] += 1
            key = "same_owner_at_correct_coordinate" if point == v1_owner else "same_owner_at_wrong_coordinate"
            counts[key] += 1
    return dict(counts)


def attribute_additions(additions, owners, visible, truth):
    hits = additions.keys() & truth.keys()
    own = {point for point, block in additions.items() if block_owner(block, owners, visible) == point}
    typed = {point for point in hits if additions[point]["block_id"] == truth[point]}
    return dict(added=len(additions), added_correct=len(hits), added_extras=len(additions) - len(hits),
                added_correct_id=len(typed), added_own=len(own), added_own_id=len(own & typed),
                added_coordinate_hits_from_other_evidence=len(hits - own),
                additions_sha256=fingerprint(sorted(additions.items())))


def v1_baseline(cells, prior, owners, visible, truth):
    registered = {translate(cell["xyz"], prior["registration"]): cell for cell in cells}
    hits = registered.keys() & truth.keys()
    own = {point for point, cell in registered.items() if cell_owner(cell, owners, visible) == point}
    typed = {point for point in hits if registered[point]["block"] == truth[point]}
    row = dict(correct=len(hits), missing=len(truth) - len(hits), extras=len(registered) - len(hits),
               correct_id=len(typed), own=len(own), own_id=len(own & typed))
    if any(row[key] != prior[key] for key in ("correct", "missing", "extras", "correct_id")):
        raise ValueError(f"Decoded V1 baseline disagrees with its archived score: {prior['id']}")
    return registered, row


def combined_score(baseline, additions):
    return dict(correct=baseline["correct"] + additions["added_correct"],
                missing=baseline["missing"] - additions["added_correct"],
                extras=baseline["extras"] + additions["added_extras"],
                correct_id=baseline["correct_id"] + additions["added_correct_id"],
                own=baseline["own"] + additions["added_own"],
                own_id=baseline["own_id"] + additions["added_own_id"])


def depth_cache(folder, rgb, expected=None):
    fields = folder / "fields"
    receipt = read_json(fields / "receipt.json")
    depth_sha = receipt["fields_sha256"]["depth"]
    if expected is not None and depth_sha != expected:
        raise ValueError(f"V1 depth field differs from the prior calibration replay: {rgb}")
    if receipt["model_sha256"]["depth"] != V1_MODEL_SHA256:
        raise ValueError(f"Unexpected frozen V1 depth weights: {rgb}")
    check_hash(rgb, receipt["source_sha256"])
    return load_depth(fields / "depth.npz", depth_sha), depth_sha


def report(rows):
    families = sorted({row["family"] for row in rows})

    def totals(items):
        added_keys = [key for key in items[0] if key == "added" or key.startswith("added_")]
        return dict(**summarize(items), **{key: sum(row[key] for row in items) for key in added_keys})

    return dict(**totals(rows), frames=rows,
                families={family: totals([row for row in rows if row["family"] == family]) for family in families})


@torch.inference_mode()
def analyze(args):
    start = perf_counter()
    torch.set_num_threads(1)
    check_hash(args.train, TRAIN_SHA256)
    check_hash(args.baseline, BASELINE_SHA256)
    check_hash(args.challenger, CAMERA_SHA256)
    entries = cohort(args.development)
    train_entries = cohort(args.train)
    in_training = args.cohort == "training"
    if in_training:
        check_hash(args.development, TRAIN_CALIBRATION_SHA256)
        if len(entries) != 8 or len({entry["family"] for entry in entries}) != 8 or any(
                entry not in train_entries for entry in entries):
            raise ValueError("Training-only gate checks require eight known fitting frames from distinct families")
    else:
        check_hash(args.development, DEVELOPMENT_SHA256)
        if len(args.minimum_votes) != 1 or len(args.depth_arm) != 1:
            raise ValueError("Freeze one depth arm and minimum-vote gate before development scoring")
    replay_path = args.replay / "scores.json"
    replay = read_json(replay_path)
    archived = {row["id"]: row for row in replay["frames"]}
    if (replay["revision"] != LEGACY_REVISION or replay["train_sha256"] != TRAIN_SHA256
            or replay["development_sha256"] != digest(args.development)
            or replay["atlas_sha256"] != ATLAS_RECEIPT["metadata_sha256"]
            or bool(replay.get("calibration")) != in_training
            or len(archived) != len(replay["frames"]) or archived.keys() != {entry["id"] for entry in entries}):
        raise ValueError("Archived V1 replay receipts disagree with the requested inputs")
    phase2 = read_json(args.calibration)
    for key, expected in dict(train=TRAIN_SHA256, development=DEVELOPMENT_SHA256, baseline=BASELINE_SHA256,
                              challenger=CAMERA_SHA256, v1_depth_model=V1_MODEL_SHA256).items():
        if phase2["artifact_sha256"][key] != expected:
            raise ValueError(f"Frozen depth calibration used a different {key}")
    expected_depth = {row["id"]: row["depth_sha256"] for row in phase2["development_depth_diagnostics"]}
    expected_native = {arm: {row["id"]: row for row in phase2["arms"]["rgb_pose"][arm]["frames"]}
                       for arm in args.depth_arm}
    baseline = torch.load(args.baseline, weights_only=True, map_location="cpu")
    reader, saved = load_reader(args.challenger)
    common_checkpoint_settings(baseline, saved, TRAIN_SHA256)
    model = NativeReader(len(baseline["materials"])).eval()
    model.load_state_dict(baseline["weights"])
    intrinsic = np.asarray(saved["intrinsic"])
    rays = patch_rays(saved["size"], intrinsic)
    tools = legacy_tools(args.legacy, args.runtime)
    frame_rows = []
    v1_rows = []
    arms = {name: {votes: defaultdict(list) for votes in args.minimum_votes} for name in args.depth_arm}
    for entry in entries:
        identifier = entry["id"]
        prior = archived[identifier]
        if entry["family"] != prior["family"]:
            raise ValueError(f"Archived V1 family differs: {identifier}")
        rgb = args.root / "frames" / identifier / "rgb.png"
        folder = args.replay / identifier / "build"
        rgb_sha = check_hash(rgb, prior["rgb_sha256"])
        cells, quads, source_hashes = load_cells(folder, prior["pack_sha256"], tools)
        footprint = source_footprint(quads, saved["size"])
        reserved = {cell["xyz"] for cell in cells}
        ids, confidence, votes, depth, valid, ray, rotation = predicted_fields(rgb, model, reader, saved, rays)
        variants, depth_sha = {"learned_depth": depth}, None
        if any(name != "learned_depth" for name in args.depth_arm):
            raw, depth_sha = depth_cache(folder, rgb, None if in_training else expected_depth[identifier])
            variants, _ = substitute_depth(raw, depth, valid, phase2["fit"])
        frozen = {}
        for name in args.depth_arm:
            centers = (world_centers(votes, intrinsic, rotation) if name == "learned_depth"
                       else invert(ray, variants[name], rotation))
            build = build_from_centers(centers, ids, confidence, baseline["materials"])
            blocks = build["blocks"]
            support = winner_support(build, centers, ids, confidence)
            transform, inliers = source_alignment(cells, blocks)
            turn = transform["turn"] if transform["accepted"] else None
            additions = {minimum: proposed_additions(blocks, support, footprint, reserved, turn,
                                                       transform["translation"], minimum)
                         for minimum in args.minimum_votes}
            frozen[name] = build, support, transform, inliers, additions

        # Scoring labels and V1 truth registration enter only after the source decisions are fixed.
        _, owners, visible = frame(args.root, entry, "train")
        registration = prior["registration"]
        truth = {tuple(block["xyz_world"]): block["block_id"] for block in visible.values()}
        registered, v1 = v1_baseline(cells, prior, owners, visible, truth)
        meta = dict(id=identifier, family=entry["family"])
        v1_rows.append(dict(**meta, **v1, registration=registration))
        per_arm = {}
        for name, (build, support, transform, inliers, additions) in frozen.items():
            blocks = build["blocks"]
            native = score_build(entry, build, owners, visible)
            if not in_training and dict(native, registration=list(native["registration"])) != expected_native[name][identifier]:
                raise ValueError(f"Native build differs from the phase-2 control for {name} on {identifier}")
            per_arm[name] = dict(**transform,
                                 agreement_audit=audit_agreements(inliers, cells, blocks, owners, visible,
                                                                 registration, truth),
                                 camera_independent_reference_registration=native["registration"],
                                 camera_winners=len(blocks), camera_build_sha256=fingerprint(build))
            for minimum, (unregistered, admission) in additions.items():
                proposed = {translate(point, registration): block for point, block in unregistered.items()}
                added = attribute_additions(proposed, owners, visible, truth)
                arms[name][minimum]["source_aligned"].append(
                    dict(**meta, **combined_score(v1, added), **admission, **added))
                oracle, oracle_admission = proposed_additions(blocks, support, footprint, registered, 0,
                                                              native["registration"], minimum)
                oracle_added = attribute_additions(oracle, owners, visible, truth)
                arms[name][minimum]["independent_reference_alignment"].append(
                    dict(**meta, **combined_score(v1, oracle_added), **oracle_admission, **oracle_added))
        frame_rows.append(dict(**meta, rgb_sha256=rgb_sha, v1_artifacts=source_hashes, depth_sha256=depth_sha,
                               v1_selected_projection_cells=len(quads), footprint_patches=int(footprint.sum()),
                               arms=per_arm))
        print(f"Audited {identifier}", flush=True)

    return dict(
        scope=args.cohort, captured_split="train", train_sha256=TRAIN_SHA256,
        snapshot_sha256=digest(args.development), baseline_sha256=BASELINE_SHA256, challenger_sha256=CAMERA_SHA256,
        depth_calibration_sha256=digest(args.calibration), v1_scores_sha256=digest(replay_path),
        legacy_revision=LEGACY_REVISION, evaluator_sha256=digest(Path(__file__)),
        alignment=dict(pixel_radius=MATCH_RADIUS, turns_degrees=[0, 90, 180, 270],
                       minimum_support=MINIMUM_ALIGNMENT_SUPPORT, minimum_margin=MINIMUM_ALIGNMENT_MARGIN,
                       noncollinear=True, matching="Nearest native winner to each unique decoded V1 cell center"),
        admission="Keep every decoded V1 voxel and ID. Extras require a noncolliding transformed position, a "
                  "winner outside the V1 selected chart-cell projections, and exact-XYZ vote support.",
        scoring="Source-aligned candidates inherit the original V1 registration. The oracle independently "
                "registers the native build against visible truth with translation only. It estimates opportunity "
                "for the same frozen evidence and gate and is not used to make source decisions.",
        v1=report(v1_rows), frames=frame_rows, arms={
            name: {str(minimum): {alignment: report(rows) for alignment, rows in choices.items()}
                   for minimum, choices in thresholds.items()} for name, thresholds in arms.items()},
        elapsed_seconds=perf_counter() - start, torch=str(torch.__version__), numpy=np.__version__,
    )


def self_test():
    # Distinct screen cells with one invertible turn/shift and an out-of-footprint candidate.
    points = [(0, 0, 0), (2, 0, 0), (0, 2, 1), (1, 1, 3)]
    turn, shift = 1, (10, 20, 30)
    cells, blocks = [], []
    for index, point in enumerate(points):
        patch = index * 3
        x = PATCH_SIZE * patch + PATCH_SAMPLE_CENTER
        quad = [[x - 2, 0], [x + 2, 0], [x + 2, 5], [x - 2, 5]]
        cells.append(dict(xyz=translate(rotate(point, turn), shift), quad=quad))
        blocks.append(dict(xyz=point, evidence_xy=[patch, 0]))
    extra = dict(xyz=(3, 4, 5), evidence_xy=[15, 0])
    blocks.append(extra)
    footprint = source_footprint(np.asarray([cell["quad"] for cell in cells]), (18, 2))
    source, inliers = source_alignment(cells, blocks)
    assert source["accepted"] and source["turn"] == turn and source["translation"] == shift
    assert len(inliers) == len(cells)
    assert not source_alignment(cells[:-1], blocks)[0]["accepted"]
    line = [dict(cell, xyz=(0, i, 0)) for i, cell in enumerate(cells)]
    collinear = [dict(block, xyz=(0, i, 0)) for i, block in enumerate(blocks)]
    assert not source_alignment(line, collinear)[0]["accepted"]
    support = {block["xyz"]: 8 for block in blocks}
    reserved = {cell["xyz"] for cell in cells}
    added, counts = proposed_additions(blocks, support, footprint, reserved, turn, shift, 8)
    assert added == {translate(rotate(extra["xyz"], turn), shift): extra}
    assert counts == dict(vote_supported=5, outside_v1_footprint=1, colliding_v1_voxels=0)
    assert not proposed_additions(blocks, support, footprint, reserved, turn, shift, 16)[0]


def main():
    if sys.argv[1:] == ["--self-test"]:
        self_test()
        print("Source alignment, footprint, and admission smoke check passed")
        return
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "train", "development", "baseline", "challenger", "legacy", "runtime",
                 "replay", "calibration", "out"):
        parser.add_argument("--" + name, type=lambda path: Path(path).resolve(), required=True)
    parser.add_argument("--cohort", choices=("training", "development"), default="development")
    parser.add_argument("--depth-arm", choices=DEPTH_ARMS, nargs="+", default=["learned_depth"])
    parser.add_argument("--minimum-votes", choices=MINIMUM_VOTES, nargs="+", type=int, default=[8])
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Use a fresh report path")
    if len(args.depth_arm) != len(set(args.depth_arm)) or len(args.minimum_votes) != len(set(args.minimum_votes)):
        parser.error("Depth arms and vote thresholds must be distinct")
    result = analyze(args)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
