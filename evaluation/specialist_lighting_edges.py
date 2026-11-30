"""Grade raw RGB contrast on identical-geometry lighting pairs without fitting."""

import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image

from evaluation.pretrained_normal_audit import auc
from evaluation.texture_anchor_census import lighting_pair, read
from training.dataset import digest, frame


PRIMARY_SHA = "9675952400e72361f7d10cf5732316dcf13dc6f60151903f5413aa78844cc69e"
SECONDARY_SHA = "e413583f535ea2d907784b5e52d40a354c2876486d2cfc51e8f57fc3439e459d"
PITCH, OFFSET = 4, 2
SAMPLE_CAP = 4096
THRESHOLDS = (2, 5, 10)
LUMA_WEIGHTS = np.asarray([.2126, .7152, .0722], dtype=np.float32)
CARDINAL_NEIGHBORS = ((np.s_[:, :-1], np.s_[:, 1:]), (np.s_[:-1, :], np.s_[1:, :]))
GROUPS = ("parallel_depth_step", "coplanar_different_owners", "within_one_face",
          "step_same_id", "step_different_id", "coplanar_same_id", "coplanar_different_id",
          "step_unit_depth_tangent_neighbor", "step_unit_neighbor_same_id")


def eligible_pair(root, entry, split):
    folder = root / "frames" / entry["id"]
    child_receipt = folder / "frame.json"
    if digest(child_receipt) != entry["frame_sha256"]:
        raise ValueError(f"Frame receipt changed on {entry['id']}")
    child = read(child_receipt)
    noon_name = entry["id"].removesuffix("-afternoon") + "-noon"
    if (child["id"], child["family"], child["split"], child["lighting"], child["parent_id"]) != (
            entry["id"], entry["family"], split, "afternoon", noon_name):
        raise ValueError(f"Unexpected nonsealed afternoon frame identity: {entry['id']}")
    parent = folder.parent / noon_name
    if not (parent / "frame.json").is_file():
        return None, "No matching noon parent"
    noon = read(parent / "frame.json")
    if (noon["id"], noon["family"], noon["split"], noon["lighting"]) != (noon_name, entry["family"], split, "noon"):
        raise ValueError(f"Noon source identity differs for {entry['id']}")
    return (folder, parent, child, noon), None


def rgb_contrast(path):
    with Image.open(path) as image:
        samples = np.asarray(image.convert("RGB"), dtype=np.float32)[OFFSET::PITCH, OFFSET::PITCH]
    return [samples[b] - samples[a] for a, b in CARDINAL_NEIGHBORS]


def face_lookup(owners, visible, labels):
    count = int(owners.max()) + 1
    normals, xyz = np.zeros((count, 3), dtype=np.int16), np.zeros((count, 3), dtype=np.int32)
    offsets = np.zeros(count, dtype=np.float64)
    owner_id, material = np.zeros(count, dtype=np.int32), np.zeros(count, dtype=np.int32)
    eligible = np.zeros(count, dtype=bool)
    vocabulary = {name: i + 1 for i, name in enumerate(sorted({b["block_id"] for b in visible.values()}))}
    for face in labels["faces"]:
        fid = face["id"]
        block = visible.get(fid)
        if block is None or block["geometry_kind"] != "full_cube":
            continue
        normal = np.asarray(face["normal_world"], dtype=np.float64)
        if not np.isin(normal, (-1, 0, 1)).all() or np.abs(normal).sum() != 1:
            raise ValueError(f"Visible full cube has a noncardinal face normal: {fid}")
        eligible[fid] = True
        normals[fid] = normal
        offsets[fid] = normal @ face["corners_world"][0]
        xyz[fid] = block["xyz_world"]
        owner_id[fid] = block["id"]
        material[fid] = vocabulary[block["block_id"]]
    return normals, offsets, xyz, owner_id, material, eligible


def edge_masks(left, right, lookup):
    normals, offsets, xyz, blocks, material, eligible = lookup
    visible = eligible[left] & eligible[right]
    same_facing = (normals[left] == normals[right]).all(-1)
    plane_delta = offsets[right] - offsets[left]
    same_plane = np.isclose(plane_delta, 0, atol=1e-7, rtol=0)
    different_owners = blocks[left] != blocks[right]
    same_id = material[left] == material[right]
    step = visible & same_facing & ~same_plane & different_owners
    coplanar = visible & same_facing & same_plane & different_owners
    within = visible & (left == right)

    delta = xyz[right] - xyz[left]
    tangent_manhattan = (np.abs(delta) * (normals[left] == 0)).sum(-1)
    unit_neighbor = step & np.isclose(np.abs(plane_delta), 1., atol=1e-7, rtol=0) & (tangent_manhattan == 1)
    return dict(zip(GROUPS, (step, coplanar, within, step & same_id, step & ~same_id,
                            coplanar & same_id, coplanar & ~same_id, unit_neighbor, unit_neighbor & same_id), strict=True))


def fixed_subset(values, seed):
    if len(values) <= SAMPLE_CAP:
        return values
    rng = np.random.default_rng(int(sha256(seed.encode()).hexdigest()[:16], 16))
    return values[np.sort(rng.choice(len(values), SAMPLE_CAP, replace=False))]


def summarize(values):
    if len(values) == 0:
        return dict(sampled=0, thresholds={})
    vectors = values.reshape(-1, 2, 3)
    signed = vectors @ LUMA_WEIGHTS
    absolute = np.abs(signed)
    opposite = np.sign(signed[:, 0]) != np.sign(signed[:, 1])
    cos_denom = np.prod(np.linalg.norm(vectors, axis=-1), axis=1)
    cos = (vectors[:, 0] * vectors[:, 1]).sum(-1) / np.maximum(cos_denom, 1e-8)
    thresholds = {}
    for limit in THRESHOLDS:
        noon, afternoon = (absolute >= limit).T
        both = noon & afternoon
        flipped = opposite & both
        thresholds[str(limit)] = dict(noon_strong=int(noon.sum()), afternoon_strong=int(afternoon.sum()),
                both_strong=int(both.sum()), both_strong_sign_reversals=int(flipped.sum()),
                sign_reversal_fraction_of_both=float(flipped.sum() / both.sum()) if both.any() else None,
                noon_strong_retained_same_sign=int((both & ~opposite).sum()),
                same_sign_strong_retention=float((both & ~opposite).sum() / noon.sum()) if noon.any() else None,
                noon_strong_dropped_below_threshold=int((noon & ~afternoon).sum()),
                strong_median_rgb_contrast_direction_cosine=float(np.median(cos[both])) if both.any() else None)
    return dict(sampled=len(values), median_abs_luma_noon=float(np.median(absolute[:, 0])),
                median_abs_luma_afternoon=float(np.median(absolute[:, 1])),
                median_abs_luma_change=float(np.median(np.abs(absolute[:, 1] - absolute[:, 0]))),
                q90_abs_luma_noon=float(np.quantile(absolute[:, 0], .9)),
                q90_abs_luma_afternoon=float(np.quantile(absolute[:, 1], .9)), thresholds=thresholds)


def discrimination(groups):
    def strengths(values):
        luma = np.abs(values.reshape(-1, 2, 3) @ LUMA_WEIGHTS)
        signed = values.reshape(-1, 2, 3) @ LUMA_WEIGHTS
        both = luma.min(axis=1)
        stable = np.where(np.sign(signed[:, 0]) == np.sign(signed[:, 1]), both, 0)
        return dict(noon=luma[:, 0], afternoon=luma[:, 1], minimum_both=both, same_sign_minimum_both=stable)

    comparisons = (
        ("parallel_depth_step", "coplanar_different_owners"),
        ("parallel_depth_step", "within_one_face"),
        ("step_same_id", "coplanar_same_id"),
        ("step_different_id", "coplanar_different_id"),
        ("step_unit_neighbor_same_id", "coplanar_same_id"),
    )
    result = {}
    for positive, negative in comparisons:
        positives, negatives = strengths(groups[positive]), strengths(groups[negative])
        result[f"{positive}_vs_{negative}"] = {
            key: auc(value, negatives[key]) if len(value) and len(negatives[key]) else None
            for key, value in positives.items()}
    return result


def measure_pair(root, entry, split):
    eligible, reason = eligible_pair(root, entry, split)
    if eligible is None:
        return None, reason
    afternoon, noon, child, parent = eligible
    noon_rgb, afternoon_rgb = noon / "rgb.png", afternoon / "rgb.png"
    if digest(noon_rgb) != parent["files"]["rgb.png"] or digest(afternoon_rgb) != child["files"]["rgb.png"]:
        raise ValueError(f"Source RGB changed for {entry['id']}")
    noon_contrast, afternoon_contrast = rgb_contrast(noon_rgb), rgb_contrast(afternoon_rgb)

    # Screenshot contrasts are complete before opening camera, block states, or visible face labels.
    labels = read(afternoon / "labels.json")
    paired = lighting_pair(afternoon, child, labels)
    if not (paired and paired["available"] and paired["exact_camera"] and paired["different_rgb"]):
        return None, "Pair failed camera/labels/world/RGB checks"
    if digest(afternoon / "world-readback.json") != child["files"]["world-readback.json"]:
        raise ValueError(f"World receipt changed for {entry['id']}")
    _, owners, visible = frame(root, entry, split)
    noon_labels = read(noon / "labels.json")
    if (labels["frame_id"], noon_labels["frame_id"]) != (entry["id"], parent["id"]):
        raise ValueError("Label frame identity changed")
    # Secondary readback JSON has reordered object keys. Verify every parsed field instead of
    # demanding byte identity. The raster must still match byte for byte.
    matched_raster = child["files"]["labels.npz"] == parent["files"]["labels.npz"]
    matched_world = read(afternoon / "world-readback.json") == read(noon / "world-readback.json")
    matched_labels = ({key: val for key, val in labels.items() if key != "frame_id"} ==
                      {key: val for key, val in noon_labels.items() if key != "frame_id"})
    if not (matched_raster and matched_world and matched_labels):
        return None, "Pair has a different raster, parsed world or parsed visible labels"
    paired.update(identical_raster=matched_raster, identical_parsed_world=matched_world,
                  identical_parsed_labels_except_frame_id=matched_labels)
    lookup = face_lookup(owners, visible, labels)
    sampled = owners[OFFSET::PITCH, OFFSET::PITCH]
    grouped = defaultdict(list)
    for (a, b), noon_field, afternoon_field in zip(CARDINAL_NEIGHBORS, noon_contrast, afternoon_contrast, strict=True):
        for group, mask in edge_masks(sampled[a], sampled[b], lookup).items():
            grouped[group].append(np.column_stack((noon_field[mask], afternoon_field[mask])))
    raw = {name: np.concatenate(spans) for name, spans in grouped.items()}
    evaluation = {name: fixed_subset(values, f'{entry["id"]}/{name}') for name, values in raw.items()}
    evidence = dict(**entry, noon=paired, afternoon_rgb_sha256=child["files"]["rgb.png"],
                    noon_rgb_sha256=parent["files"]["rgb.png"],
                    groups={name: dict(available=len(raw[name]), **summarize(values)) for name, values in evaluation.items()},
                    auc=discrimination(evaluation))
    return (evidence, evaluation), None


def rollups(records):
    def aggregate(subset):
        combined = {name: np.concatenate([data[name] for _, data in subset]) for name in GROUPS}
        return dict(pairs=len(subset), groups={name: dict(
            available=sum(row["groups"][name]["available"] for row, _ in subset),
            pairs_with_samples=sum(bool(len(data[name])) for _, data in subset), **summarize(values))
            for name, values in combined.items()}, auc=discrimination(combined))

    family = {row["family"] for row, _ in records}
    return dict(**aggregate(records), families={name: aggregate([item for item in records if item[0]["family"] == name])
                                                for name in sorted(family)}) if records else dict(pairs=0, families={})


def run(root, primary, secondary):
    start = perf_counter()
    cohorts, excluded, skipped = {}, [], []
    for role, path, expected, split in (("primary", primary, PRIMARY_SHA, "train"),
                                        ("secondary", secondary, SECONDARY_SHA, "validation")):
        snapshot = read(path)
        if digest(path) != expected or snapshot["producer_split"] != split:
            raise ValueError(f"Expected the frozen nonsealed {role} manifest")
        pairs = []
        for entry in snapshot["frames"]:
            if entry["family"] == "screen-wall":
                excluded.append(entry["id"])
                continue
            pair, reason = measure_pair(root, entry, split)
            if pair is not None:
                pairs.append(pair)
                print(f"{role}: verified matched source pair {entry['id']}", flush=True)
            else:
                skipped.append(dict(id=entry["id"], reason=reason))
        cohorts[role] = pairs
    combined = cohorts["primary"] + cohorts["secondary"]
    return dict(artifact_sha256=dict(primary=PRIMARY_SHA, secondary=SECONDARY_SHA, evaluator=digest(Path(__file__))),
                scope="Frozen development families except the entire motivating screen-wall family. Source contrasts "
                      "use only RGB. Reference labels enter after both contrasts to check capture integrity and edge classes.",
                definition="Horizontal or vertical neighboring patch centers spaced four pixels. Full cube first-visible "
                           "faces only. A depth step crosses different parallel signed planes with the same-facing normal. "
                           "The unit-neighbor slice requires a one-block plane-gap and one tangential block step. "
                           "Physical contact is not asserted. Luma polarity refers to the fixed image-axis order.",
                metrics="8-bit RGB and Rec.709 luma contrast. Samples are correlated within each frame. Report strong "
                        "retention and sign reversals at fixed luma thresholds, and contrast-only AUC before and after requiring same polarity.",
                sample_cap_per_group_per_pair=SAMPLE_CAP, luma_thresholds=THRESHOLDS, excluded=excluded, skipped=skipped,
                summary=rollups(combined), cohorts={role: dict(**rollups(items), frames=[row for row, _ in items])
                                                   for role, items in cohorts.items()}, elapsed_seconds=perf_counter() - start)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--primary", type=Path, default=Path("datasets/camera-relative/development.json"))
    parser.add_argument("--secondary", type=Path, default=Path("datasets/camera-relative/secondary.json"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = run(args.root, args.primary, args.secondary)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8", newline="\n") as output:
        json.dump(result, output, indent=2, allow_nan=False)
        output.write("\n")


if __name__ == "__main__":
    main()
