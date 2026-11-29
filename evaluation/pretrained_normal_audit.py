"""Compare frozen MoGe-facing and Depth Anything cues at the same visible boundaries."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
from PIL import Image

from training.dataset import digest, frame


NORMAL_SHA256 = "24eacb5dc7a2c54c7bc98f7de085ffbed79ad006ea5b664c2c2cdc02ff3a52f0"
DEPTH_SHA256 = "fcf51f1b230362b28690bb9d1809bf0431f29cad20534e3f589bd7285547f20d"
STRIDE = 4
OFFSET = 2


def load_field(folder, receipt, name):
    path = folder / (name + ".npz")
    if digest(path) != receipt["fields_sha256"][name]:
        raise ValueError(f"Frozen field differs: {path}")
    with np.load(path, allow_pickle=False) as data:
        field = data["value"]
    if not np.isfinite(field).all():
        raise ValueError(f"Invalid field: {path}")
    return field


def sampled_field(field, size):
    native = Image.fromarray(field.astype(np.float32)).resize(size, Image.Resampling.BILINEAR)
    return np.asarray(native)[OFFSET::STRIDE, OFFSET::STRIDE]


def auc(positives, negatives):
    if not len(positives) or not len(negatives):
        return None
    ranked = np.sort(negatives)
    below = np.searchsorted(ranked, positives, side="left")
    through = np.searchsorted(ranked, positives, side="right")
    return float(np.mean(below + through) / (2 * len(ranked)))


def relations(pairs, normals, planes, predicted_normal, inverse_depth):
    left, right = pairs
    two_surfaces = (left > 0) & (right > 0)
    parallel = (normals[left] == normals[right]).all(-1)
    same_plane = parallel & np.isclose(planes[left], planes[right], rtol=0, atol=1e-7)
    groups = {"same_plane": two_surfaces & same_plane,
              "fold": two_surfaces & ~parallel,
              "parallel_plane_change": two_surfaces & parallel & ~same_plane}
    n0, n1 = predicted_normal
    d0, d1 = inverse_depth
    metrics = {"normal_jump": 1 - np.clip((n0 * n1).sum(-1), -1, 1),
               "relative_depth_jump": np.abs(d0 - d1)}
    return {group: {key: value[mask] for key, value in metrics.items()} for group, mask in groups.items()}


def summarize(groups):
    output = {}
    for group, rows in groups.items():
        output[group] = {key: np.concatenate(values) for key, values in rows.items()}
    negative = output["same_plane"]
    return {group: {"pair_count": len(values["normal_jump"]),
                    "against_same_plane_auc": {key: auc(value, negative[key]) for key, value in values.items()}}
            for group, values in output.items() if group != "same_plane"} | {
                "same_plane": {"pair_count": len(negative["normal_jump"])}}


def analyze(root, snapshot, replay):
    manifest = json.loads(snapshot.read_text(encoding="utf-8"))
    if manifest["producer_split"] != "train":
        raise ValueError("Expected the frozen primary development cohort")
    legacy = json.loads((replay / "scores.json").read_text(encoding="utf-8"))
    if legacy["development_sha256"] != digest(snapshot):
        raise ValueError("Replay and benchmark snapshot differ")
    archived = {row["id"]: row for row in legacy["frames"]}
    names = ("same_plane", "fold", "parallel_plane_change")
    metrics = ("normal_jump", "relative_depth_jump")
    pooled = {name: {metric: [] for metric in metrics} for name in names}
    orientation_errors = []
    counts = Counter()
    results = []
    for entry in manifest["frames"]:
        identifier = entry["id"]
        folder = replay / identifier / "build/fields"
        source_rgb = root / "frames" / identifier / "rgb.png"
        receipt_path = folder / "receipt.json"
        receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
        rgb_sha = digest(source_rgb)
        if (receipt["source_sha256"], receipt["model_sha256"], archived[identifier]["rgb_sha256"]) != (
                rgb_sha, {"normal": NORMAL_SHA256, "depth": DEPTH_SHA256}, rgb_sha):
            raise ValueError(f"Field provenance differs: {identifier}")
        with Image.open(source_rgb) as image:
            size = image.size
        n_field = load_field(folder, receipt, "normal")
        normal = np.stack([sampled_field(n_field[..., channel], size) for channel in range(3)], axis=-1)
        length = np.linalg.norm(normal, axis=-1, keepdims=True)
        normal = normal / np.maximum(length, 1e-8)
        inverse = sampled_field(load_field(folder, receipt, "depth"), size)

        rgb, owners, _ = frame(root, entry, "train")
        labels = json.loads((rgb.parent / "labels.json").read_text(encoding="utf-8"))
        sampled = owners[OFFSET::STRIDE, OFFSET::STRIDE]
        normals = np.zeros((int(owners.max()) + 1, 3), dtype=np.float64)
        offsets = np.zeros(len(normals), dtype=np.float64)
        for face in labels["faces"]:
            index = face["id"]
            if 0 < index < len(normals):
                normals[index] = face["normal_world"]
                offsets[index] = normals[index] @ face["corners_world"][0]
        foreground = sampled > 0
        expected = normals[sampled[foreground]] @ np.asarray(labels["camera"]["world_to_camera_rotation"]).T
        dot = (normal[foreground] * expected).sum(-1)
        error = np.rad2deg(np.arccos(np.clip(dot, -1, 1)))
        orientation_errors.append(error)
        counts["visible_native_samples"] += len(error)
        counts["visible_samples_with_nonzero_normal"] += int((length[..., 0][foreground] > 1e-8).sum())
        paired = {name: {metric: [] for metric in metrics} for name in names}
        for first, second in ((np.s_[:, :-1], np.s_[:, 1:]), (np.s_[:-1, :], np.s_[1:, :])):
            current = relations((sampled[first], sampled[second]), normals, offsets,
                                (normal[first], normal[second]), (inverse[first], inverse[second]))
            for name in names:
                for metric in metrics:
                    paired[name][metric].append(current[name][metric])
                    pooled[name][metric].append(current[name][metric])
        results.append(dict(id=identifier, family=entry["family"], field_receipt_sha256=digest(receipt_path),
                            normal_median_angle_degrees=float(np.median(error)), relations=summarize(paired)))
    all_errors = np.concatenate(orientation_errors)
    return dict(snapshot_sha256=digest(snapshot), evaluator_sha256=digest(Path(__file__)),
                normal_sha256=NORMAL_SHA256, depth_sha256=DEPTH_SHA256, counts=counts,
                normal_error_degrees={str(q): float(np.quantile(all_errors, q)) for q in (0.5, 0.9)},
                scope="Both frozen maps consume the same RGB. First-visible face directions and physical plane "
                      "offsets define diagnostic classes only. AUC compares two adjacent sampled pixels in "
                      "fold or parallel-plane-change pairs against sampled pairs on the same plane. Counts "
                      "are correlated within images and exclude transitions to background.",
                relations=summarize(pooled), frames=results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "snapshot", "replay", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    contents = json.dumps(analyze(args.root, args.snapshot, args.replay), indent=2, allow_nan=False)
    with args.out.open("x", encoding="utf-8") as output:
        output.write(contents + "\n")


if __name__ == "__main__":
    main()
