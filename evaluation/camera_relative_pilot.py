"""Score matched native geometry and frozen-winner material on fresh development families."""

import argparse
from collections import Counter
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import __version__ as pillow_version
import torch

from evaluation.material_atlas_probe import Atlas, GRID, load_atlas
from evaluation.material_atlas_swap import CROP_SIZE, NATIVE_PATCH_SIZE, predict_materials, report
from evaluation.material_swap import fingerprint, typed_matches
from evaluation.position_support import builds_from_votes
from evaluation.score import score
from evaluation.training_report import trace
from training.dataset import digest, frame
from unrenderer.camera_relative import build_from_centers, load_reader, predict_maps, world_centers
from unrenderer.native import NativeReader, native_rgb


GEOMETRIES = ("regression", "camera_true_pose", "camera_rgb_pose")
MATERIALS = ("learned", "atlas_closed")
TRAIN_SHA256 = "e9a61164ddc1024ca535bfb65849b75fe7f6fe95353e6db813e5dfd693986c75"
DEVELOPMENT_SHA256 = "9675952400e72361f7d10cf5732316dcf13dc6f60151903f5413aa78844cc69e"
ATLAS_RECEIPT = {
    "metadata_sha256": "f33529ac90984827e82bf8720d8bd122e11f1386fb6c49a70379437a3c4c54a2",
    "png_sha256": "49b477fbfe5f2171c2529e3ffe1722f09fee5a094de2b6b99831512b8601c950",
    "client_sha256": "4508d006323f24fa02876310c192d739af56516eb259000ac50f0909a68c9a2d",
}


def cohort(path):
    entries = json.loads(path.read_text(encoding="utf-8"))["frames"]
    names = {entry["id"] for entry in entries}
    unsafe = any(name in (".", "..") or Path(name).name != name for name in names)
    if not entries or len(names) != len(entries) or unsafe:
        raise ValueError(f"Expected distinct frame IDs in {path}")
    return entries


def common_checkpoint_settings(baseline, challenger, train_sha):
    if baseline["version"] != 2 or baseline.get("native_relative_loss"):
        raise ValueError("Expected an original native regression baseline")
    if baseline["snapshot"] != train_sha or challenger["snapshot"] != train_sha:
        raise ValueError("Both checkpoints must use the frozen fitting cohort")
    for setting in ("materials", "size", "epochs", "seed", "shuffle_seed"):
        if baseline[setting] != challenger[setting]:
            raise ValueError(f"Checkpoint settings differ: {setting}")
    if tuple(baseline["size"]) != (360, 225):
        raise ValueError("Expected native 4-pixel patches from 1440 × 900 screenshots")
    vocabulary = baseline["materials"]
    if vocabulary != sorted(set(vocabulary)):
        raise ValueError("Expected a shared sorted training vocabulary of unique material IDs")


def rotation_error(estimated, truth):
    residual = np.asarray(estimated, dtype=np.float64) @ truth.T
    radians = np.arccos(np.clip((np.trace(residual) - 1) / 2, -1, 1))
    return float(np.rad2deg(radians))


def pose_angles(rotation):
    x, y, z = rotation[2]
    return np.rad2deg([np.arctan2(-x, -z), np.arctan2(-y, np.hypot(x, z))]).tolist()


def rotation_row(entry, truth, estimated, presets, intrinsic_error):
    closest = min(presets, key=lambda preset: rotation_error(preset["rotation"], truth))
    return dict(id=entry["id"], family=entry["family"], expected_yaw_pitch_deg=pose_angles(truth),
                predicted_yaw_pitch_deg=pose_angles(estimated), rotation_error_deg=rotation_error(estimated, truth),
                nearest_train_preset_yaw_pitch_deg=[closest["angle_deg"], closest["elevation_deg"]],
                nearest_train_preset_error_deg=rotation_error(closest["rotation"], truth),
                max_intrinsic_difference=intrinsic_error)


def rotation_report(rows):
    errors = [row["rotation_error_deg"] for row in rows]
    nearest_errors = [row["nearest_train_preset_error_deg"] for row in rows]
    within_2 = sum(error <= 2 for error in errors)
    within_5 = sum(error <= 5 for error in errors)
    return dict(frame_count=len(rows), within_2_deg=within_2, within_5_deg=within_5,
                accuracy_within_2_deg=within_2 / len(rows), accuracy_within_5_deg=within_5 / len(rows),
                mean_rotation_error_deg=float(np.mean(errors)),
                median_rotation_error_deg=float(np.median(errors)), max_rotation_error_deg=max(errors),
                mean_nearest_train_preset_error_deg=float(np.mean(nearest_errors)))


def measure(entry, build, cached, owners, visible, catalog):
    placement = score(build, visible)
    registration = placement["registration"]
    traced = trace(build, owners, visible, registration)
    points = list(traced)
    own = {point for point, (owned, _) in traced.items() if owned}
    truth = {tuple(block["xyz_world"]): block["block_id"] for block in visible.values()}
    learned_ids = [material for _, material in traced.values()]
    patches = [tuple(block["evidence_xy"]) for block in build["blocks"]]
    atlas_ids = [cached[patch]["atlas_closed"] for patch in patches]
    learned = typed_matches(learned_ids, points, truth)
    atlas = typed_matches(atlas_ids, points, truth)
    if len(learned) != placement["correct_id"]:
        raise ValueError("Learned material and placement scorer disagree")
    totals = len(truth) + len(points)
    common = dict(id=entry["id"], family=entry["family"], **placement, own=len(own),
                  own_in_atlas_catalog=sum(truth[point] in catalog for point in own))
    frozen = dict(id=entry["id"], family=entry["family"], registration=registration,
                  winners=len(points), positions_and_winning_patches_sha256=fingerprint(
                      sorted((point, *patch) for point, patch in zip(points, patches, strict=True))))
    return frozen, {
        "learned": dict(**common, own_id=len(learned & own)),
        "atlas_closed": dict(**{**common, "correct_id": len(atlas),
                                "position_id_f1": 2 * len(atlas) / totals if totals else 1},
                             own_id=len(atlas & own), changed_materials=sum(
                                 a != b for a, b in zip(atlas_ids, learned_ids, strict=True)),
                             correct_id_gained=len(atlas - learned), correct_id_lost=len(learned - atlas),
                             own_id_gained=len((atlas - learned) & own), own_id_lost=len((learned - atlas) & own)),
    }


def material_report(rows, families):
    result = report(rows, families)
    groups = [(result, rows)]
    groups.extend((result["families"][family], [row for row in rows if row["family"] == family])
                  for family in families)
    for group, subset in groups:
        for key in ("own_in_atlas_catalog", "changed_materials", "correct_id_gained", "correct_id_lost",
                    "own_id_gained", "own_id_lost"):
            if key in subset[0]:
                group[key] = sum(row[key] for row in subset)
    return result


@torch.inference_mode()
def analyze(args):
    start = perf_counter()
    torch.set_num_threads(1)
    paths = dict(train=args.train, development=args.development,
                 baseline=args.baseline, challenger=args.challenger)
    hashes = {key: digest(path) for key, path in paths.items()}
    for key, observed in hashes.items():
        expected = getattr(args, f"{key}_sha256")
        if expected is not None and observed != expected.lower():
            raise ValueError(f"Artifact does not match its pinned SHA-256: {paths[key]}")

    training, entries = cohort(args.train), cohort(args.development)
    family_counts = Counter(entry["family"] for entry in entries)
    if len(family_counts) != 8 or set(family_counts.values()) != {2}:
        raise ValueError("Expected two fresh development frames in each of eight held-out families")
    if set(family_counts) & {entry["family"] for entry in training}:
        raise ValueError("Fitting and development families overlap")
    if {entry["id"] for entry in entries} & {entry["id"] for entry in training}:
        raise ValueError("Fitting and development frame IDs overlap")

    baseline = torch.load(args.baseline, weights_only=True, map_location="cpu")
    challenger, saved = load_reader(args.challenger)
    common_checkpoint_settings(baseline, saved, hashes["train"])
    regression = NativeReader(len(baseline["materials"])).eval()
    regression.load_state_dict(baseline["weights"])
    vocabulary = baseline["materials"]
    atlas = load_atlas(args.atlas, frozenset(vocabulary))
    if atlas.receipt != ATLAS_RECEIPT:
        raise ValueError("Expected the exact Java 26.3 atlas used by the previous 16 × 16 crop evaluation")
    # Closed and open shortlists are independent in Atlas.rank. Discard the unused open work.
    atlas = Atlas(atlas.descriptors, atlas.templates, {"atlas_closed": atlas.catalogs["atlas_closed"]}, atlas.receipt)
    catalog = atlas.support["atlas_closed"]
    if not catalog:
        raise ValueError("The atlas has no mapped IDs from the common training vocabulary")

    geometry_rows = {geometry: [] for geometry in GEOMETRIES}
    material_rows = {geometry: {material: [] for material in MATERIALS} for geometry in GEOMETRIES}
    rotations, crop_receipts = [], []
    presets = saved["pose_presets"]
    intrinsic = np.asarray(saved["intrinsic"])
    for index, entry in enumerate(entries, start=1):
        rgb = args.root / "frames" / entry["id"] / "rgb.png"
        image = native_rgb(rgb)
        if image.shape[-2:] != (900, 1440):
            raise ValueError(f"Unexpected image dimensions for {entry['id']}")
        logits, xyz, _ = regression(image[None])
        confidence, ids = (tensor.numpy() for tensor in logits[0].softmax(0).max(0))
        maps = predict_maps(rgb, challenger, saved)
        estimated = np.asarray(maps["rotation"])
        baseline_build = builds_from_votes(logits[0], xyz[0], vocabulary, baseline["size"])["independent"]

        def camera_build(rotation):
            centers = world_centers(maps["votes"], intrinsic, rotation)
            return build_from_centers(centers, ids, confidence, vocabulary)

        # Establish both RGB-only geometries before opening any held-out label file.
        rgb_build = camera_build(estimated)
        _, owners, visible = frame(args.root, entry, "train")
        record = json.loads((rgb.parent / "frame.json").read_text(encoding="utf-8"))
        if record["family"] != entry["family"] or record["client_sha256"] != atlas.receipt["client_sha256"]:
            raise ValueError(f"Frame family or atlas client differs on {entry['id']}")
        camera = json.loads((rgb.parent / "labels.json").read_text(encoding="utf-8"))["camera"]
        truth = np.asarray(camera["world_to_camera_rotation"], dtype=np.float64)
        intrinsic_error = float(np.max(np.abs(intrinsic - np.asarray(camera["K"]))))
        rotations.append(rotation_row(entry, truth, estimated, presets, intrinsic_error))
        builds = dict(regression=baseline_build, camera_true_pose=camera_build(truth), camera_rgb_pose=rgb_build)
        camera_patches = [{tuple(block["evidence_xy"]) for block in builds[geometry]["blocks"]}
                          for geometry in ("camera_true_pose", "camera_rgb_pose")]
        rotations[-1]["camera_pose_arms_shared_winning_patches"] = len(camera_patches[0] & camera_patches[1])
        crop_start = perf_counter()
        cached = predict_materials(rgb, atlas, builds)
        crop_receipts.append(dict(id=entry["id"], unique_crops=len(cached), atlas_seconds=perf_counter() - crop_start))
        for geometry, build in builds.items():
            frozen, rows = measure(entry, build, cached, owners, visible, catalog)
            geometry_rows[geometry].append(frozen)
            for material, row in rows.items():
                material_rows[geometry][material].append(row)
        print(f"Scored {index}/{len(entries)} {entry['id']}", flush=True)

    families = sorted(family_counts)
    return dict(
        scope="Fresh development families held out of both fits; producer split train",
        manifests=dict(train=hashes["train"], development=hashes["development"], frames=entries, families=families),
        checkpoints=dict(baseline=hashes["baseline"], challenger=hashes["challenger"],
                         epochs=baseline["epochs"], seed=baseline["seed"], shuffle_seed=baseline["shuffle_seed"]),
        geometry_rule="Same baseline foreground, material logits, and confidence across arms. Camera arms "
                      "retrieve challenger center and depth; the true-pose arm supplies reference rotation. "
                      "Choose one coordinate-overlap translation per frame and geometry for both material arms.",
        material_rule="Highest confidence winning baseline patch provides learned material. The same patch "
                      "determines the fixed clipped screenshot crop for closed-atlas lookup.",
        crop=dict(native_pixels=CROP_SIZE, atlas_grid=GRID, patch_pixels=NATIVE_PATCH_SIZE),
        atlas=atlas.receipt, vocabulary=vocabulary, atlas_catalog=sorted(catalog),
        candidate_catalog_sizes={"learned": len(vocabulary), "atlas_closed": len(catalog)},
        pose_presets=presets, intrinsic_from_training=saved["intrinsic"],
        rotation=dict(**rotation_report(rotations), frames=rotations, families={
            family: rotation_report([row for row in rotations if row["family"] == family]) for family in families}),
        geometry={geometry: dict(frozen_geometry=geometry_rows[geometry], material_arms={
            material: material_report(rows, families) for material, rows in arms.items()})
            for geometry, arms in material_rows.items()},
        code_sha256={name: digest(Path(operation.__code__.co_filename)) for name, operation in {
            "evaluator": analyze, "scorer": score, "ownership": trace, "camera_reader": predict_maps,
            "regression_reader": NativeReader.forward, "regression_decoder": builds_from_votes,
            "atlas_swap": predict_materials, "atlas_matcher": load_atlas, "dataset": frame}.items()},
        torch=str(torch.__version__), numpy=np.__version__, pillow=pillow_version,
        elapsed_seconds=perf_counter() - start, crop_receipts=crop_receipts,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "train", "development", "baseline", "challenger", "atlas", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name, default in (("train", TRAIN_SHA256), ("development", DEVELOPMENT_SHA256),
                          ("baseline", None), ("challenger", None)):
        parser.add_argument(f"--{name}-sha256", default=default)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Use a fresh report path")
    result = analyze(args)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as output:
        json.dump(result, output, indent=2, allow_nan=False)
        output.write("\n")


if __name__ == "__main__":
    main()
