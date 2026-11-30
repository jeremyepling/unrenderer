"""Audit frozen patch proposals against first-visible photographed owners."""

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from evaluation.calibrated_depth_pilot import (
    BASELINE_SHA256, CAMERA_SHA256, V1_MODEL_SHA256, check_hash, invert, substitute_depth,
)
from evaluation.calibrated_depth_support import CALIBRATION_SHA256, read_frozen_calibration
from evaluation.camera_relative_pilot import DEVELOPMENT_SHA256, TRAIN_SHA256, cohort, common_checkpoint_settings
from evaluation.depth_offset_headroom import translation
from evaluation.depth_prior_pilot import fixed_score, secondary_receipts
from evaluation.material_swap import fingerprint
from evaluation.position_support import builds_from_votes
from evaluation.pretrained_normal_audit import NORMAL_SHA256
from evaluation.pretrained_normal_pose import choose_rotation
from evaluation.pretrained_plane_continuity import receipt
from evaluation.pretrained_plane_smoothing import primary_inputs, secondary_inputs
from evaluation.pretrained_pose_depth_ablation import POSE_RECEIPT_SHA256
from evaluation.secondary_depth_check import SECONDARY_SHA256
from training.camera_relative import SAMPLE_INDEX
from training.dataset import digest, frame
from unrenderer.camera_relative import (
    PATCH_SIZE, build_from_centers, load_reader, patch_rays, predict_maps, world_centers,
)
from unrenderer.native import NativeReader, native_rgb


NATIVE = "rgb_native"
CAMERA = "rgb_camera"
AFFINE = "depth_affine"
ANCHORED = "depth_anchored"
NORMALS = "rgb_camera_normals"
COMBINED = "depth_affine_normals"
ARMS = (NATIVE, CAMERA, AFFINE, ANCHORED, NORMALS, COMBINED)
MODES = ("ordinary", "common_affine")
RANKS = (1, 3)


@dataclass
class Proposals:
    build: dict
    points: np.ndarray
    valid: np.ndarray


def camera_proposals(centers, ids, confidence, vocabulary):
    valid = (ids > 0) & np.isfinite(confidence) & np.isfinite(centers).all(-1)
    collation = build_from_centers(centers, ids, confidence, vocabulary)
    points = np.zeros(centers.shape, dtype=np.int32)
    if valid.any():
        anchor = centers[valid][confidence[valid].argmax()]
        points[valid] = np.rint(centers[valid] - anchor).astype(np.int32)
    return Proposals(collation, points, valid)


def source_proposals(rgb, raw_depth, normals, model, camera, saved, intrinsic, rays, fit):
    logits, xyz, _ = model(native_rgb(rgb)[None])
    logits, xyz = logits[0], xyz[0]
    confidence, ids = (tensor.numpy() for tensor in logits.softmax(0).max(0))
    ranks = (logits[1:].argsort(dim=0, descending=True, stable=True)[:max(RANKS)] + 1).permute(1, 2, 0).numpy()
    foreground = ids > 0
    if not np.array_equal(ids[foreground], ranks[foreground, 0]):
        raise ValueError("Foreground material rank and native decoder disagree")

    maps = predict_maps(rgb, camera, saved)
    votes, rotation = maps["votes"], maps["rotation"]
    depth = votes[..., 2].astype(np.float64)
    comparable = foreground & np.isfinite(confidence) & np.isfinite(votes).all(-1) & (depth > 0)
    if not comparable.any():
        raise ValueError(f"No common foreground samples for {rgb}")
    ray = rays + votes[..., :2] / np.where(comparable, depth, 1)[..., None]
    depths, _ = substitute_depth(raw_depth, depth, comparable, fit)
    if normals.shape != (*comparable.shape, 3):
        raise ValueError("Frozen normal evidence grid differs from native sample grid")
    refined, selection = choose_rotation(rotation, normals, comparable)
    vocabulary = saved["materials"]
    arms = {
        NATIVE: Proposals(builds_from_votes(logits, xyz, vocabulary, saved["size"])["independent"],
                          xyz.round().int().permute(1, 2, 0).numpy(), foreground),
        CAMERA: camera_proposals(world_centers(votes, intrinsic, rotation), ids, confidence, vocabulary),
        AFFINE: camera_proposals(invert(ray, depths["v1_global_affine"], rotation), ids, confidence, vocabulary),
        ANCHORED: camera_proposals(invert(ray, depths["v1_anchored_affine"], rotation), ids, confidence, vocabulary),
        NORMALS: camera_proposals(world_centers(votes, intrinsic, refined), ids, confidence, vocabulary),
        COMBINED: camera_proposals(invert(ray, depths["v1_global_affine"], refined), ids, confidence, vocabulary),
    }
    for name, proposal in arms.items():
        if name != NATIVE and not np.array_equal(proposal.valid, comparable):
            raise ValueError(f"Source geometry changed common camera eligibility for {name}")
        for block in proposal.build["blocks"]:
            x, y = block["evidence_xy"]
            if (not proposal.valid[y, x] or tuple(proposal.points[y, x]) != block["xyz"]
                    or vocabulary[ranks[y, x, 0] - 1] != block["block_id"]):
                raise ValueError(f"Pre-collision bank disagrees with output winner for {name}")
        offered = {tuple(point) for point in proposal.points[proposal.valid].tolist()}
        if offered != {block["xyz"] for block in proposal.build["blocks"]}:
            raise ValueError(f"Pre-collision bank disagrees with offered positions for {name}")

    # The camera arms share exactly this source-selected phase origin. Rebase the native arm to it
    # with its existing rounded coordinate at the same patch, so a common shift means the same thing.
    sample = int(np.flatnonzero(comparable.ravel())[confidence[comparable].argmax()])
    y, x = map(int, np.unravel_index(sample, comparable.shape))
    origins = {name: tuple(map(int, proposal.points[y, x])) for name, proposal in arms.items()}
    if not arms[NATIVE].valid[y, x] or any(origins[name] != (0, 0, 0) for name in ARMS if name != NATIVE):
        raise ValueError("Shared source anchor could not rebase the methods")
    return arms, ranks, (x, y), origins, selection


def photographed_samples(owners, visible):
    sampled = owners[SAMPLE_INDEX::PATCH_SIZE, SAMPLE_INDEX::PATCH_SIZE]
    face_to_owner = np.full(int(owners.max()) + 1, -1, dtype=np.int64)
    blocks = sorted({block["id"]: block for block in visible.values()}.values(), key=lambda block: block["id"])
    owner_to_index = {block["id"]: i for i, block in enumerate(blocks)}
    for face, block in visible.items():
        face_to_owner[face] = owner_to_index[block["id"]]
    patch_owners = face_to_owner[sampled].ravel()
    known = np.flatnonzero(patch_owners >= 0)
    ordered = known[np.argsort(patch_owners[known], kind="stable")]
    grouped, starts = np.unique(patch_owners[ordered], return_index=True)
    groups = dict(zip(grouped.tolist(), np.split(ordered, starts[1:]), strict=True)) if len(grouped) else {}
    return blocks, patch_owners, groups


def material_candidates(ranks, expected):
    return {rank: (ranks[:, :rank] == expected).any(-1) for rank in RANKS}


def owner_stages(available, xy_matches, owner_material, winner_xy, winner_own, winner_material):
    hits = available & xy_matches
    stages = dict(eligible_patches=int(available.sum()), exact_owned_patches=int(hits.sum()),
                  any_exact_xyz=winner_xy, owned_xyz=bool(hits.any()), final_owned_xyz=winner_own)
    for rank in RANKS:
        valid_id = available & owner_material[rank]
        id_offered = bool(valid_id.any())
        stages.update({
            f"id_top{rank}": id_offered,
            f"separate_top{rank}": stages["owned_xyz"] and id_offered,
            f"joint_top{rank}": bool((hits & valid_id).any()),
            f"final_owned_patch_top{rank}": winner_own and winner_material[rank],
        })
    return stages


def register_arms(entry, arms, origins, owners, visible, truth):
    ordinary = {name: translation(proposal.build, truth) for name, proposal in arms.items()}
    common = {name: [shift - anchor for shift, anchor in zip(ordinary[AFFINE], origins[name], strict=True)]
              for name in ARMS}
    shifts = dict(zip(MODES, (ordinary, common), strict=True))
    placement, winners = {}, {}
    for mode, arm_shifts in shifts.items():
        placement[mode] = {}
        winners[mode] = {}
        for name, proposal in arms.items():
            shift = arm_shifts[name]
            placement[mode][name] = fixed_score(entry, proposal.build, owners, visible, truth, shift)
            winners[mode][name] = {
                tuple(point + delta for point, delta in zip(block["xyz"], shift, strict=True)): block
                for block in proposal.build["blocks"]
            }
    return shifts, placement, winners


def audit_owners(blocks, patch_owners, groups, arms, ranks, shifts, winners, vocab):
    width = ranks.shape[1]
    flat_rank = ranks.reshape(-1, ranks.shape[-1])
    valid = {name: proposal.valid.ravel() for name, proposal in arms.items()}
    points = {name: proposal.points.reshape(-1, 3) for name, proposal in arms.items()}
    empty = np.empty(0, dtype=np.int64)
    rows = []
    for index, block in enumerate(blocks):
        positions = groups.get(index, empty)
        xyz = tuple(block["xyz_world"])
        expected = vocab.get(block["block_id"], -1)
        owner_material = material_candidates(flat_rank[positions], expected)
        row = dict(owner_id=block["id"], xyz=xyz, block_id=block["block_id"], geometry=block["geometry_kind"],
                   sampled_patches=len(positions), material_in_vocabulary=expected > 0, modes={})
        for mode, arm_shifts in shifts.items():
            row["modes"][mode] = methods = {}
            for name, shift in arm_shifts.items():
                winner = winners[mode][name].get(xyz)
                winner_own = False
                winner_material = dict.fromkeys(RANKS, False)
                if winner:
                    x, y = winner["evidence_xy"]
                    winner_index = y * width + x
                    winner_own = bool(patch_owners[winner_index] == index)
                    winner_material = {rank: bool((flat_rank[winner_index, :rank] == expected).any())
                                       for rank in RANKS}
                target = np.asarray(xyz) - shift
                methods[name] = owner_stages(valid[name][positions], (points[name][positions] == target).all(-1),
                                             owner_material, winner is not None, winner_own, winner_material)
        rows.append(row)
    return rows


def counts(rows):
    stages = Counter(owners=len(rows), sampled_owners=sum(row["sampled_patches"] > 0 for row in rows),
                     sampled_patches=sum(row["sampled_patches"] for row in rows),
                     in_vocabulary=sum(row["material_in_vocabulary"] for row in rows))
    for row in rows:
        stages.update(row["stages"])
        stages["eligible_owners"] += row["stages"]["eligible_patches"] > 0
    return dict(stages)


def result_counts(owner_rows, mode, method):
    selected = [{**row, "stages": row["modes"][mode][method]} for row in owner_rows]
    return dict(all=counts(selected), full_cube=counts([row for row in selected if row["geometry"] == "full_cube"]),
                decorative=counts([row for row in selected if row["geometry"] != "full_cube"]))


def common_union(owner_rows, placement, winners):
    """Maximum sourced owner-ID recall at exactly the fixed affine voxel budget."""
    mode = "common_affine"
    baseline = winners[mode][AFFINE]
    baseline_metrics = placement[mode][AFFINE]
    outputs = len(baseline)
    truth = {row["xyz"]: row["block_id"] for row in owner_rows}
    baseline_true = {point for point in baseline if point in truth}
    results = {}
    for name, methods in (("rgb_pair", (NATIVE, CAMERA)), ("all_geometry", ARMS)):
        result = dict(methods=methods)
        for rank in RANKS:
            field = f"joint_top{rank}"
            supported = {row["xyz"] for row in owner_rows
                         if any(row["modes"][mode][arm][field] for arm in methods)}
            # The oracle may retain any untouched affine winner. Select supported fixes first,
            # then fill with the baseline's true coordinates before the baseline's extras.
            chosen = set(sorted(supported)[:outputs])
            for point in sorted(baseline_true) + sorted(baseline.keys() - baseline_true):
                if len(chosen) == outputs:
                    break
                chosen.add(point)
            own_retained = sum(row["xyz"] in chosen - supported
                               and row["modes"][mode][AFFINE]["final_owned_patch_top1"] for row in owner_rows)
            baseline_typed = sum(point in baseline_true and baseline[point]["block_id"] == truth[point]
                                 for point in chosen - supported)
            correct = len(chosen & truth.keys())
            extras = len(chosen) - correct
            if len(chosen) != outputs or extras > baseline_metrics["extras"]:
                raise ValueError("Common union exceeds the fixed affine comparison budget")
            own_id = len(chosen & supported) + own_retained
            correct_id = len(chosen & supported) + baseline_typed
            result[f"top{rank}"] = dict(supported_owners=len(supported), selected_owned_id=own_id,
                                        selected_owned_id_gain=own_id - baseline_metrics["own_id"],
                                        owners_unselected_by_output_budget=len(supported - chosen),
                                        outputs=outputs, extras=extras, correct=correct,
                                        missing=len(truth) - correct, correct_id=correct_id)
        results[name] = result
    return results


def write_json(path, value):
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def source_artifact(path, arms, ranks):
    arrays = {"material_top3": ranks.astype(np.uint16)}
    for arm, proposal in arms.items():
        arrays[f"{arm}_xyz"] = proposal.points
        arrays[f"{arm}_eligible"] = proposal.valid
        winner = np.zeros(proposal.valid.shape, dtype=bool)
        for block in proposal.build["blocks"]:
            x, y = block["evidence_xy"]
            winner[y, x] = True
        arrays[f"{arm}_winner"] = winner
    np.savez_compressed(path, **arrays)
    return digest(path)


def check_replay(source, selection, normal_hash, archived, placement, expected):
    if selection != archived["selection"] or normal_hash != archived["normal_sha256"]:
        raise ValueError("Frozen normal source selection changed")
    for name, archived_name in ((AFFINE, "rgb_pose"), (COMBINED, "normal_refined_pose")):
        if fingerprint(source[name].build) != archived["builds"][archived_name]:
            raise ValueError(f"Frozen normal/depth build fingerprint changed for {name}")
    for name, expected_row in expected.items():
        if placement["ordinary"][name] != expected_row:
            raise ValueError(f"Historical ordinary control changed for {name}")


def run_fold(args, role, entries, split, read_fields, depth_rows, archived_pose, archived, owner_output,
             model, camera, saved, fit):
    intrinsic = np.asarray(saved["intrinsic"])
    rays = patch_rays(saved["size"], intrinsic)
    vocab = {name: index + 1 for index, name in enumerate(saved["materials"])}
    receipts = []
    for i, entry in enumerate(entries, 1):
        identifier = entry["id"]
        rgb = args.root / "frames" / identifier / "rgb.png"
        raw_depth, normals, normal_hash = read_fields(entry, rgb, depth_rows[identifier])
        arms, ranks, anchor, origins, selection = source_proposals(rgb, raw_depth, normals, model, camera,
                                                                 saved, intrinsic, rays, fit)
        source_hash = None
        if args.save_candidates:
            source_hash = source_artifact(args.out / "candidates" / f"{identifier}.npz", arms, ranks)

        # All source proposals, collisions and recorded fields are frozen before any label access.
        _, owners, visible = frame(args.root, entry, split)
        blocks, patch_owners, groups = photographed_samples(owners, visible)
        truth = {tuple(block["xyz_world"]): block["block_id"] for block in blocks}
        shifts, placement, winners = register_arms(entry, arms, origins, owners, visible, truth)
        expected = {name: rows[identifier] for name, rows in archived.items()}
        check_replay(arms, selection, normal_hash, archived_pose[identifier], placement, expected)
        owner_rows = audit_owners(blocks, patch_owners, groups, arms, ranks, shifts, winners, vocab)
        metrics = {mode: {arm: result_counts(owner_rows, mode, arm) for arm in ARMS} for mode in MODES}
        for mode in MODES:
            for arm, built in placement[mode].items():
                stages = metrics[mode][arm]["all"]
                if (stages["any_exact_xyz"], stages["final_owned_xyz"], stages["final_owned_patch_top1"]) != (
                        built["correct"], built["own"], built["own_id"]):
                    raise ValueError("Owner audit and decoded scorer disagree")
        for row in owner_rows:
            owner_output.write(json.dumps(dict(cohort=role, frame_id=identifier, family=entry["family"], **row),
                                          separators=(",", ":"), allow_nan=False) + "\n")
        receipts.append(dict(**entry, placement=placement, recall=metrics,
                             union=common_union(owner_rows, placement, winners), shared_anchor_evidence_xy=anchor,
                             relative_anchor_xyz=origins, candidate_artifact_sha256=source_hash,
                             depth_sha256=depth_rows[identifier]["depth_sha256"], normal_sha256=normal_hash,
                             registration_deltas={arm: [a - b for a, b in zip(shifts["ordinary"][arm],
                                                  shifts["common_affine"][arm], strict=True)] for arm in ARMS},
                             ineligible_patches={arm: dict(background=int((~arms[NATIVE].valid).sum()),
                                 foreground_geometry_invalid=int((arms[NATIVE].valid & ~proposal.valid).sum()),
                                 eligible_without_photographed_owner=int((proposal.valid.ravel() & (patch_owners < 0)).sum()))
                                 for arm, proposal in arms.items()}))
        print(f"{role} {i}/{len(entries)} {identifier}", flush=True)
    return receipts


def rollup(frames):
    placement_keys = ("correct", "missing", "extras", "correct_id", "own", "own_id")
    placement, recall, union = (defaultdict(lambda: defaultdict(Counter)) for _ in range(3))
    for row in frames:
        for mode in MODES:
            for arm in ARMS:
                placement[mode][arm].update({key: row["placement"][mode][arm][key] for key in placement_keys})
                for stratum, values in row["recall"][mode][arm].items():
                    recall[mode][arm, stratum].update(values)
        for bank, cell in row["union"].items():
            for rank in RANKS:
                union[bank][f"top{rank}"].update(cell[f"top{rank}"])
    for by_arm in placement.values():
        for result in by_arm.values():
            total = 2 * result["correct"] + result["missing"] + result["extras"]
            result.update(placement_f1=2 * result["correct"] / total if total else None,
                          position_id_f1=2 * result["correct_id"] / total if total else None)
    for bank in union.values():
        for result in bank.values():
            total = 2 * result["correct"] + result["missing"] + result["extras"]
            result.update(position_id_f1=2 * result["correct_id"] / total if total else None)
    return dict(placement=placement, recall={mode: {arm: {stratum: values for (key, stratum), values in row.items()
                                                         if key == arm} for arm in ARMS}
                                             for mode, row in recall.items()}, union=union)


@torch.inference_mode()
def run(args):
    start = perf_counter()
    torch.set_num_threads(1)
    hashes = {role: check_hash(getattr(args, role), expected) for role, expected in (
        ("train", TRAIN_SHA256), ("primary", DEVELOPMENT_SHA256), ("secondary", SECONDARY_SHA256),
        ("pose_receipt", POSE_RECEIPT_SHA256))}
    manifests = {role: cohort(getattr(args, role)) for role in ("train", "primary", "secondary")}
    families = {role: Counter(entry["family"] for entry in entries) for role, entries in manifests.items()}
    if (list(map(len, manifests.values())) != [48, 16, 16] or len(set.union(*(set(group) for group in families.values()))) != 40
            or any(set(group.values()) != {2} for group in families.values())):
        raise ValueError("Expected the frozen 48/16/16 family-disjoint manifests")

    prior = args.camera_run
    check_hash(prior / "baseline.pt", BASELINE_SHA256)
    check_hash(prior / "camera.pt", CAMERA_SHA256)
    weights = torch.load(prior / "baseline.pt", map_location="cpu", weights_only=True)
    model = NativeReader(len(weights["materials"])).eval()
    model.load_state_dict(weights["weights"])
    camera, saved = load_reader(prior / "camera.pt")
    common_checkpoint_settings(weights, saved, TRAIN_SHA256)
    fit, primary_archive, primary_depth = read_frozen_calibration(prior / "calibrated-depth.json")
    secondary_depth_dir = prior / "source-depth-secondary"
    secondary_archive, secondary_depth = secondary_receipts(secondary_depth_dir, prior / "secondary-depth.json",
                                                            manifests["secondary"])
    normals, normal_receipt = receipt(args.secondary_normals, args.secondary, NORMAL_SHA256)
    pose = json.loads(args.pose_receipt.read_text(encoding="utf-8"))
    provenance = pose["provenance"]
    if normal_receipt != provenance["secondary_normal_receipt"]:
        raise ValueError("Secondary normal cache did not match frozen pose run")

    def primary_fields(entry, rgb, frozen):
        return primary_inputs(prior / "v1-full", entry, rgb, frozen, provenance[entry["id"]])

    def secondary_fields(entry, rgb, frozen):
        return secondary_inputs(secondary_depth_dir, args.secondary_normals, entry, rgb, frozen, normals[entry["id"]])

    args.out.mkdir(parents=True, exist_ok=False)
    if args.save_candidates:
        (args.out / "candidates").mkdir()
    by_frame = {}
    with (args.out / "owners.jsonl").open("x", encoding="utf-8", newline="\n") as stream:
        for role, split, field_reader, depth, controls in (
            ("primary", "train", primary_fields, primary_depth, primary_archive),
            ("secondary", "validation", secondary_fields, secondary_depth, secondary_archive),
        ):
            pose_rows = {row["id"]: row for row in pose["folds"][role]["frames"]}
            expected = {CAMERA: controls["learned_depth"], AFFINE: controls["v1_global_affine"]}
            by_frame[role] = run_fold(args, role, manifests[role], split, field_reader, depth, pose_rows, expected,
                                      stream, model, camera, saved, fit)
            stream.flush()

    summary = dict(artifact_sha256=dict(**hashes, baseline=BASELINE_SHA256, camera=CAMERA_SHA256,
                                       calibration=CALIBRATION_SHA256, depth_model=V1_MODEL_SHA256,
                                       normal_model=NORMAL_SHA256, secondary_normal_receipt=normal_receipt,
                                       secondary_depth_receipt=provenance["secondary_depth_receipt"]),
                   code_sha256={str(Path(op.__code__.co_filename).relative_to(Path(__file__).parent.parent)):
                                digest(Path(op.__code__.co_filename)) for op in (
                                    source_proposals, register_arms, choose_rotation, translation, fixed_score,
                                    primary_inputs, secondary_inputs, frame, build_from_centers, builds_from_votes)},
                   device="cpu", torch=str(torch.__version__), numpy=np.__version__, threads=1,
                   elapsed_seconds=perf_counter() - start, owner_jsonl_sha256=digest(args.out / "owners.jsonl"),
                   evidence=dict(source="Standalone screenshot, frozen checkpoints, frozen source depth and normals. "
                                 "Shifts, owner labels, vocabulary membership and chooser results are grading only.",
                                 reference="First-visible raster face IDs mapped to unique photographed block IDs. "
                                 "All visible owners count, including owners missed by the native sampling grid.",
                                 sampling=f"Native pixel (x%{PATCH_SIZE}, y%{PATCH_SIZE})=({SAMPLE_INDEX},{SAMPLE_INDEX}).",
                                 registration="Ordinary position-only whole-build shift per arm. Common affine uses a "
                                 "single score-time affine shift after rebasing to the common source anchor patch.",
                                 id_rank="Top block classes from the native RGB logits, background excluded from ranks "
                                 "and patches with top-1 background excluded entirely.",
                                 joint="One eligible patch belonging to that photographed block offers exact registered "
                                 "XYZ and ID at rank k. Separate allows two eligible patches of that same owner.",
                                 final="Ordinary high-confidence winner at the target cell. Final owned patch top3 is "
                                 "rank availability on that winner, while top1 is the actual output.",
                                 union="Reference-only union at common affine registration and affine output count, "
                                 "retaining affine winners where available. No output count or extras increase. "
                                 "No candidate additions, translation refits or learned chooser."),
                   vocabulary=saved["materials"], producer_splits=dict(primary="train", secondary="validation"),
                   cohorts={role: dict(summary=rollup(rows), families={family: rollup([
                       row for row in rows if row["family"] == family]) for family in families[role]}, frames=rows)
                            for role, rows in by_frame.items()})
    write_json(args.out / "summary.json", summary)


def self_test():
    active = np.array([True, True, False])
    xyz = np.array([True, False, True])
    id_offers = material_candidates(np.array([[4, 2, 1], [2, 4, 3], [2, 4, 3]]), 2)
    result = owner_stages(active, xyz, id_offers, True, False, {1: True, 3: True})
    assert result["owned_xyz"] and result["separate_top1"] and not result["joint_top1"]
    assert result["joint_top3"] and not result["final_owned_patch_top3"]
    assert result["eligible_patches"] == 2 and result["exact_owned_patches"] == 1
    raster = np.zeros((4, 4), dtype=np.int64)
    raster[2, 2], raster[2, 3] = 3, 4
    blocks, patch_owners, groups = photographed_samples(raster, {3: {"id": 7}, 4: {"id": 9}})
    assert [block["id"] for block in blocks] == [7, 9] and patch_owners.tolist() == [0]
    assert groups[0].tolist() == [0] and 1 not in groups


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--save-candidates", action="store_true")
    for name in ("root", "camera-run", "secondary-normals", "out"):
        parser.add_argument(f"--{name}", type=Path)
    for name, default in (("train", "datasets/camera-relative/train.json"),
                          ("primary", "datasets/camera-relative/development.json"),
                          ("secondary", "datasets/camera-relative/secondary.json"),
                          ("pose-receipt", "experiments/pretrained-depth-prior/normal-pose.json")):
        parser.add_argument(f"--{name}", type=Path, default=Path(default))
    args = parser.parse_args()
    if args.self_test:
        self_test()
        print("Separate and joint ranks, masked votes, owner collisions and sampled coverage passed")
        return
    if any(getattr(args, option) is None for option in ("root", "camera_run", "secondary_normals", "out")):
        parser.error("--root, --camera-run, --secondary-normals and --out are required")
    run(args)


if __name__ == "__main__":
    main()
