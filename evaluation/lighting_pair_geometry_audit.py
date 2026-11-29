"""Compare frozen RGB geometry on matched noon and afternoon development captures."""

import argparse
from collections import defaultdict
from inspect import unwrap
import json
from pathlib import Path

import numpy as np
import torch

from evaluation.calibrated_depth_pilot import (BASELINE_SHA256, CAMERA_SHA256, check_hash, medians,
                                               predicted_fields, reference_groups, score_build)
from evaluation.calibrated_depth_support import CALIBRATION_SHA256
from evaluation.camera_relative_pilot import (DEVELOPMENT_SHA256, TRAIN_SHA256, cohort,
                                              common_checkpoint_settings, rotation_error)
from evaluation.texture_anchor_census import lighting_pair, read
from evaluation.training_report import summarize
from training.camera_relative import SAMPLE_INDEX
from training.dataset import digest, frame
from unrenderer.camera_relative import PATCH_SIZE, build_from_centers, load_reader, patch_rays, world_centers
from unrenderer.native import NativeReader


CENSUS_SHA256 = "7c46f886a797596b32390c79c852702aaf28830a7ffb094277afaa477000c3bf"


def replay_capture(rgb, model, reader, saved, rays, intrinsic):
    ids, confidence, votes, depth, valid, _, rotation = predicted_fields(rgb, model, reader, saved, rays)
    centers = world_centers(votes, intrinsic, rotation)
    build = build_from_centers(centers, ids, confidence, saved["materials"])
    return build, depth, valid, rotation


def depth_summary(changes):
    return dict(owners=len(changes), median_signed_afternoon_minus_noon_blocks=float(np.median(changes))
                if len(changes) else None, median_absolute_blocks=float(np.median(np.abs(changes)))
                if len(changes) else None)


def own_winner_depths(build, depth, owners, visible, registration):
    sampled = owners[SAMPLE_INDEX::PATCH_SIZE, SAMPLE_INDEX::PATCH_SIZE]
    result = {}
    for block in build["blocks"]:
        x, y = block["evidence_xy"]
        owner = visible.get(int(sampled[y, x]))
        point = tuple(a + b for a, b in zip(block["xyz"], registration, strict=True))
        if owner is not None and tuple(owner["xyz_world"]) == point:
            result[point] = depth[y, x]
    return result


@torch.inference_mode()
def analyze(args):
    torch.set_num_threads(1)
    hashes = {name: check_hash(getattr(args, name), expected) for name, expected in (
        ("development", DEVELOPMENT_SHA256), ("baseline", BASELINE_SHA256), ("challenger", CAMERA_SHA256),
        ("census", CENSUS_SHA256), ("prior", CALIBRATION_SHA256))}
    entries = cohort(args.development)
    census = read(args.census)
    if census["snapshot_sha256"] != DEVELOPMENT_SHA256 or census["producer_split"] != "train":
        raise ValueError("Lighting census must cover producer-train frames from the frozen development manifest")
    pairs = {row["id"]: row["lighting_pair"] for row in census["frames"]}
    prior = {row["id"]: row for row in read(args.prior)["arms"]["rgb_pose"]["learned_depth"]["frames"]}
    if len(entries) != 16 or pairs.keys() != prior.keys() or pairs.keys() != {row["id"] for row in entries}:
        raise ValueError("Expected the 16 frozen lighting pairs and RGB controls")

    baseline = torch.load(args.baseline, weights_only=True, map_location="cpu")
    reader, saved = load_reader(args.challenger)
    common_checkpoint_settings(baseline, saved, TRAIN_SHA256)
    model = NativeReader(len(saved["materials"])).eval()
    model.load_state_dict(baseline["weights"])
    intrinsic = np.asarray(saved["intrinsic"])
    rays = patch_rays(saved["size"], intrinsic)

    rows = []
    metrics = defaultdict(list)
    paired_depths = []
    winning_depths = []
    for entry in entries:
        name = entry["id"]
        pair = pairs[name]
        if not (pair["available"] and pair["lighting"] == "noon" and pair["exact_label_and_world_hashes"]
                and pair["exact_camera"] and pair["different_rgb"]):
            raise ValueError(f"Expected a matched noon parent for {name}")
        noon_entry = dict(id=pair["id"], family=entry["family"], frame_sha256=pair["frame_sha256"])
        afternoon_folder = args.root / "frames" / name
        noon_folder = args.root / "frames" / noon_entry["id"]
        predicted = {label: replay_capture(folder / "rgb.png", model, reader, saved, rays, intrinsic)
                     for label, folder in (("afternoon", afternoon_folder), ("noon", noon_folder))}

        # Models and decoder have already consumed only RGB. Receipts and labels enter for paired scoring.
        afternoon_rgb, owners, visible = frame(args.root, entry, "train")
        noon_rgb, noon_owners, noon_visible = frame(args.root, noon_entry, "train")
        record = read(afternoon_folder / "frame.json")
        noon_record = read(noon_folder / "frame.json")
        labels = read(afternoon_folder / "labels.json")
        check_hash(afternoon_folder / "world-readback.json", record["files"]["world-readback.json"])
        if (record["lighting"] != "afternoon" or lighting_pair(afternoon_folder, record, labels) != pair
                or visible != noon_visible or not np.array_equal(owners, noon_owners)):
            raise ValueError(f"Lighting pair geometry differs: {name}")
        scores = {}
        own_depth = {}
        for label, reference in (("afternoon", entry), ("noon", noon_entry)):
            build, depth, _, _ = predicted[label]
            scores[label] = score_build(reference, build, owners, visible)
            metrics[label].append(scores[label])
            own_depth[label] = own_winner_depths(build, depth, owners, visible, scores[label]["registration"])
        afternoon = scores["afternoon"]
        if {**afternoon, "registration": list(afternoon["registration"])} != prior[name]:
            raise ValueError(f"Afternoon RGB control differs from archived score: {name}")
        depth_a, valid_a, rotation_a = predicted["afternoon"][1:]
        depth_n, valid_n, rotation_n = predicted["noon"][1:]
        _, groups = reference_groups(owners, visible, labels["camera"], valid_a & valid_n)
        drift = medians(depth_a - depth_n, groups)
        paired_depths.extend(drift.tolist())
        shared = own_depth["afternoon"].keys() & own_depth["noon"].keys()
        winner_drift = np.array([own_depth["afternoon"][point] - own_depth["noon"][point] for point in shared])
        winning_depths.extend(winner_drift.tolist())
        rows.append(dict(id=name, family=entry["family"], pair=pair, score=scores,
                         afternoon_rgb_sha256=record["files"][afternoon_rgb.name],
                         noon_rgb_sha256=noon_record["files"][noon_rgb.name],
                         rotation_drift_degrees=rotation_error(rotation_a, rotation_n),
                         depth_drift_common_owner_patches=depth_summary(drift),
                         depth_drift_own_winners_in_both=depth_summary(winner_drift)))
        print(f"Scored {name} and verified its archived RGB control", flush=True)

    totals = {label: summarize(scored) for label, scored in metrics.items()}
    rotation_drifts = [row["rotation_drift_degrees"] for row in rows]
    return dict(artifact_sha256=hashes, scope="Sixteen paired afternoon/noon screenshots from the same frozen "
                "development families. Camera, first-hit labels and world are identical within each pair. "
                "Observed lighting changes are mild. The audit measures lighting-pair sensitivity.",
                registration="Each screenshot has its own position-overlap translation, as in the archived scorer. "
                "Changing translations can contribute to differences in matched owners.",
                common_owner_depth="For each photographed owner, take the median per-patch afternoon-minus-noon "
                "predicted depth at the same patch locations retained as valid foreground in both inputs.",
                both_winner_depth="For owners correctly placed and supported by their own winner in both inputs, "
                "compare the depths of the two winning patches. The patches may differ.",
                archived_afternoon_controls=len(prior), scores=totals,
                afternoon_minus_noon={key: val - totals["noon"][key] for key, val in totals["afternoon"].items()},
                changed_registration_pairs=sum(row["score"]["afternoon"]["registration"] !=
                                               row["score"]["noon"]["registration"] for row in rows),
                rotation_drift_degrees=dict(median=float(np.median(rotation_drifts)), maximum=max(rotation_drifts)),
                depth_drift_common_owner_patches=depth_summary(np.array(paired_depths)),
                depth_drift_own_winners_in_both=depth_summary(np.array(winning_depths)), frames=rows,
                code_sha256={name: digest(Path(unwrap(operation).__code__.co_filename)) for name, operation in {
                    "audit": analyze, "inference": predicted_fields, "decoder": build_from_centers,
                    "score": score_build, "pair_verifier": lighting_pair, "dataset": frame}.items()},
                torch=str(torch.__version__), torch_cpu_threads=torch.get_num_threads())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "development", "baseline", "challenger", "census", "prior", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Use a fresh report path")
    result = analyze(args)
    with args.out.open("x", encoding="utf-8") as output:
        json.dump(result, output, indent=2, allow_nan=False)
        output.write("\n")
    print(json.dumps(result["scores"], indent=2))


if __name__ == "__main__":
    main()
