"""Diagnose Front 100 transfer with reference rotation and owner-center depth substitutions."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import torch

from evaluation import front100_pretrained_transfer as transfer
from evaluation.calibrated_depth_pilot import (
    BASELINE_SHA256, CAMERA_SHA256, check_hash, invert, predicted_fields, score_build, substitute_depth,
)
from evaluation.calibrated_depth_support import CALIBRATION_SHA256, read_frozen_calibration
from evaluation.camera_relative_pilot import TRAIN_SHA256, common_checkpoint_settings
from evaluation.depth_prior_pilot import fixed_score
from evaluation.material_swap import fingerprint
from evaluation.multi_face_material import MIN_FACE_PATCHES, material_results
from evaluation.pretrained_lattice_phase import located_sets, preservation
from evaluation.pretrained_normal_audit import OFFSET, STRIDE
from evaluation.pretrained_normal_pose import PITCH_OFFSETS, choose_rotation
from training.dataset import digest
from unrenderer.camera_relative import build_from_centers, load_reader, patch_rays, world_centers
from unrenderer.native import NativeReader, native_rgb


TRANSFER_RECEIPT_SHA256 = "de85dd9088d495e285a8e843cf46e1ff24bb4c83df4ad7bf9ecb8d369c7a21bb"
SOURCES = ("rgb_only", "depth_and_normals")
ORACLES = ("reference_rotation", "reference_center_depth", "reference_rotation_and_center_depth")
ARMS = (*SOURCES, *ORACLES)


def depth_targets(affine, valid, owners, visible, eye, rotation):
    forward = np.asarray(rotation)[2]
    ray_depths = np.zeros(int(owners.max()) + 1, dtype=np.float64)
    by_block = {}
    for face, block in visible.items():
        location = tuple(block["xyz_world"])
        if location not in by_block:
            by_block[location] = float((np.asarray(location) + .5 - eye) @ forward)
        ray_depths[face] = by_block[location]
    sampled = owners[OFFSET::STRIDE, OFFSET::STRIDE]
    labeled = valid & (sampled > 0)
    reference = ray_depths[sampled[labeled]]
    depths = np.asarray(list(by_block.values()))
    if not len(depths) or not (np.isfinite(depths) & (depths > 0)).all():
        raise ValueError("Visible owners must have finite positive true camera-center depth")
    changed = affine.copy()
    changed[labeled] = reference
    return changed, depths, labeled


def depth_clip_audit(raw_inverse, valid, visible_depth, labeled, fit):
    near, far = fit["clip_depth_blocks"]
    slope, intercept = fit["global_affine"]
    inverse = slope * raw_inverse[valid] + intercept
    close = int((inverse > 1 / near).sum())
    distant = int((inverse < 1 / far).sum())
    return dict(
        source_valid_patches=int(valid.sum()), source_patches_with_reference_owner=int(labeled.sum()),
        predicted_clipped_near=close, predicted_clipped_far=distant,
        predicted_clipped_fraction=transfer.ratio(close + distant, len(inverse)),
        visible_centers=len(visible_depth), visible_center_below_train_near=int((visible_depth < near).sum()),
        visible_center_above_train_far=int((visible_depth > far).sum()),
        visible_center_depth_blocks=dict(minimum=float(visible_depth.min()), median=float(np.median(visible_depth)),
                                         maximum=float(visible_depth.max())),
    )


def report_group(rows):
    scores = {arm: transfer.report_scores([row["scores"][arm] for row in rows]) for arm in ARMS}
    for summary in scores.values():
        summary.update(material_oracle_own_id_covered_ceiling=summary["own_in_vocabulary"],
                       material_oracle_own_id_all_visible_ceiling=summary["own"])
    shifts = {arm: defaultdict(Counter) for arm in ORACLES}
    clip = Counter()
    material = Counter()
    for row in rows:
        clip.update({key: value for key, value in row["depth_clip"].items() if isinstance(value, int)})
        material.update(row["reference_grouped_material"])
        for arm, differences in row["versus_joint"].items():
            for metric, counts in differences.items():
                shifts[arm][metric].update(counts)
    close, far = clip["predicted_clipped_near"], clip["predicted_clipped_far"]
    pitch = Counter(str(row["normal_pose_pitch_offset_degrees"]) for row in rows)
    return dict(frame_count=len(rows), scores=scores, versus_joint=shifts,
                reference_grouped_material=dict(**material, best_patch_accuracy_in_vocabulary=transfer.ratio(
                    material["best_patch_correct"], material["in_catalog"]),
                    pixel_weighted_faces_accuracy_in_vocabulary=transfer.ratio(
                        material["pixel_weighted_faces_correct"], material["in_catalog"])),
                depth_clip=dict(**clip, predicted_clipped_fraction=transfer.ratio(close + far, clip["source_valid_patches"]),
                                visible_center_outside_train_clip_fraction=transfer.ratio(
                                    clip["visible_center_below_train_near"] + clip["visible_center_above_train_far"],
                                    clip["visible_centers"])),
                normal_pose_pitch_offsets_degrees=pitch,
                normal_pose_pitch_limit_hits=sum(abs(row["normal_pose_pitch_offset_degrees"]) == max(PITCH_OFFSETS)
                                                 for row in rows))


@torch.inference_mode()
def run(args):
    started = perf_counter()
    torch.set_num_threads(1)
    fixture = args.fixture_root / "frames" / transfer.DATASET
    entries, release = transfer.read_snapshot(fixture, args.snapshot)
    check_hash(args.transfer_receipt, TRANSFER_RECEIPT_SHA256)
    archive = transfer.read(args.transfer_receipt)
    receipt_path = args.cache / "receipt.json"
    require = dict(snapshot=args.snapshot, cache_receipt=receipt_path, evaluator=Path(transfer.__file__),
                   pose_source=Path(choose_rotation.__code__.co_filename))
    for key, path in require.items():
        check_hash(path, archive["provenance"][key])
    fields_receipt = transfer.read(receipt_path)
    transfer.require_cache_provenance(fields_receipt, args.snapshot)
    archived = transfer.unique_rows(archive["frames"])
    fields = transfer.unique_rows(fields_receipt["frames"])
    if fields.keys() != archived.keys() or fields.keys() != {entry["id"] for entry in entries}:
        raise ValueError("Expected the exact scored set of nonsealed Front 100 captures")
    run_dir = args.camera_run
    check_hash(run_dir / "baseline.pt", BASELINE_SHA256)
    check_hash(run_dir / "camera.pt", CAMERA_SHA256)
    fit, _, _ = read_frozen_calibration(run_dir / "calibrated-depth.json")
    weights = torch.load(run_dir / "baseline.pt", map_location="cpu", weights_only=True)
    baseline = NativeReader(len(weights["materials"])).eval()
    baseline.load_state_dict(weights["weights"])
    camera, saved = load_reader(run_dir / "camera.pt")
    common_checkpoint_settings(weights, saved, TRAIN_SHA256)
    intrinsic = np.asarray(saved["intrinsic"])
    rays = patch_rays(saved["size"], intrinsic)
    materials = saved["materials"]
    vocabulary = frozenset(materials)
    rows = []
    for entry in entries:
        name = entry["id"]
        field, prior = fields[name], archived[name]
        image, normal, raw = transfer.load_source(fixture, args.cache, entry, field)
        ids, confidence, votes, depth, valid, ray, rotation = predicted_fields(image, baseline, camera, saved, rays)
        affine = substitute_depth(raw, depth, valid, fit)[0]["v1_global_affine"]
        refined, choice = choose_rotation(rotation, normal, valid)

        def decode(centers):
            if not np.array_equal(valid, (ids > 0) & np.isfinite(confidence) & np.isfinite(centers).all(-1)):
                raise ValueError(f"A substitution modified frozen foreground support: {name}")
            return build_from_centers(centers, ids, confidence, materials)

        builds = dict(rgb_only=decode(world_centers(votes, intrinsic, rotation)),
                      depth_and_normals=decode(invert(ray, affine, refined)))
        if choice != prior["pose_selection"] or any(fingerprint(builds[arm]) != prior["build_sha256"][arm]
                                                   for arm in SOURCES):
            raise ValueError(f"The pinned RGB and joint source outputs did not replay: {name}")
        # Keep the background probability in normalization and offer only IDs for this material-only readout.
        probabilities = baseline(native_rgb(image)[None])[0][0].softmax(0)[1:].permute(1, 2, 0).numpy()

        # Both source builds are final before the reference pose, labels and visibility enter diagnostics.
        folder = fixture / name
        owners, visible, truth, true_rotation, _ = transfer.load_reference(folder, entry, release[name], intrinsic)
        eye = np.asarray(transfer.read(folder / "labels.json")["camera"]["eye_world"])
        target, visible_depth, labeled = depth_targets(affine, valid, owners, visible, eye, true_rotation)
        full_blocks = {face: dict(block, geometry_kind=block.get("geometry_kind", "full_cube"))
                       for face, block in visible.items()}
        grouped_material = material_results(owners[OFFSET::STRIDE, OFFSET::STRIDE], full_blocks,
                                            probabilities, materials)["all"]
        builds.update(reference_rotation=decode(invert(ray, affine, true_rotation)),
                      reference_center_depth=decode(invert(ray, target, refined)),
                      reference_rotation_and_center_depth=decode(invert(ray, target, true_rotation)))
        results, located = {}, {}
        for arm, build in builds.items():
            if arm in SOURCES:
                original = prior["scores"]["ordinary"][arm]
                # The exact archived build hash already establishes its ordinary optimal score and translation.
                row = fixed_score(entry, build, owners, visible, truth, original["registration"])
            else:
                row = score_build(entry, build, owners, visible)
            located[arm] = located_sets(build, owners, visible, truth, row["registration"])
            results[arm] = transfer.covered_counts(row, located[arm], truth, vocabulary)
            if arm in SOURCES and results[arm] != original:
                raise ValueError(f"The pinned source-only score did not replay: {name}/{arm}")
            results[arm].update(material_oracle_own_id_covered_ceiling=results[arm]["own_in_vocabulary"],
                                material_oracle_own_id_all_visible_ceiling=results[arm]["own"])
        rows.append(dict(id=name, family=entry["family"], split=entry["split"],
                         rgb_sha256=field["rgb_sha256"], field_sha256=field["field_sha256"],
                         source_controls_matched=True, normal_pose_pitch_offset_degrees=choice["applied_offset_degrees"][1],
                         scores=results, depth_clip=depth_clip_audit(raw, valid, visible_depth, labeled, fit),
                         reference_grouped_material=grouped_material,
                         versus_joint={arm: preservation(located["depth_and_normals"], located[arm]) for arm in ORACLES}))
        print(f"{name}: source controls verified, three reference substitutions scored", flush=True)
    return dict(
        scope="Reference-assisted diagnostic on the exact 24-view Front 100 transfer panel. "
              "The oracle outputs require labels and do not modify source inference.",
        controls="Reproduce the RGB-only and joint V1-affine/MoGe output hashes and archived ordinary scores.",
        substitution="Start at the joint arm. Provide true rotation only, true first-hit-owner center depth only, or both. "
                     "Depth substitution touches only valid source-predicted foreground with a visible owner and leaves "
                     "remaining foreground untouched. Preserve source center rays, V2 confidence and IDs, and decode normally.",
        scoring="One ordinary position-only integer translation per whole build. Exact owner+ID requires the originating "
                "patch to photograph that voxel. Material oracle ceilings use own-position hits with vocabulary-correctable "
                "IDs, or all own-position hits if allowing any exact ID.",
        material_readout=f"Separate no-geometry material diagnostic on true first-hit owner/face groups, using faces "
                         f"with at least {MIN_FACE_PATCHES} native samples. Read original frozen nonbackground RGB "
                         "probabilities from the strongest patch or sample-weighted face pools. Accuracy is conditional "
                         "on the covered visible owners that have at least one eligible face.",
        transfer_receipt_sha256=TRANSFER_RECEIPT_SHA256, evaluator_sha256=digest(Path(__file__)),
        provenance=archive["provenance"], calibration_sha256=CALIBRATION_SHA256,
        affine_train_clip_depth_blocks=fit["clip_depth_blocks"], frames=rows,
        results={"all_nonsealed": transfer.breakouts(rows, report_group), **{
            split: transfer.breakouts([row for row in rows if row["split"] == split], report_group)
            for split in transfer.FAMILIES_BY_SPLIT}},
        elapsed_seconds=perf_counter() - started, device="cpu", torch=str(torch.__version__), numpy=np.__version__,
    )


def self_test():
    owners = np.zeros((4, 12), dtype=np.uint16)
    owners[2, 2::4] = [1, 2, 0]
    visible = {1: dict(xyz_world=(0, 0, 4)), 2: dict(xyz_world=(0, 0, 8))}
    valid = np.array([[True, False, True]])
    base = np.array([[6., 7., 9.]])
    target, truth, labeled = depth_targets(base, valid, owners, visible, np.zeros(3), np.eye(3))
    np.testing.assert_array_equal(target, [[4.5, 7, 9]])
    np.testing.assert_array_equal(truth, [4.5, 8.5])
    np.testing.assert_array_equal(labeled, [[True, False, False]])
    fit = dict(clip_depth_blocks=[5, 8], global_affine=[1, 0])
    audit = depth_clip_audit(np.array([[1, .2, .01]]), valid, truth, labeled, fit)
    assert audit["visible_center_below_train_near"] == audit["visible_center_above_train_far"] == 1
    assert audit["predicted_clipped_near"] == audit["predicted_clipped_far"] == 1
    assert audit["predicted_clipped_fraction"] == 1


def main():
    if sys.argv[1:] == ["--self-test"]:
        self_test()
        print("Synthetic owner-center depth, common foreground and clip audit checks passed")
        return
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("fixture-root", "snapshot", "cache", "transfer-receipt", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--camera-run", default=Path("runs/camera-pilot"), type=Path)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Use a fresh private oracle receipt path")
    report = run(args)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
