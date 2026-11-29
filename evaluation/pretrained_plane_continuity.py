"""Compare RGB, depth, and normal cues for continuity of visible planes."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

from evaluation.pretrained_normal_audit import (
    DEPTH_SHA256, NORMAL_SHA256, OFFSET, STRIDE, auc, load_field, sampled_field,
)
from evaluation.texture_anchor_census import texture_group
from training.dataset import digest, frame


CLASSES = ("same_plane", "facing_change", "parallel_plane_change")
PLANE_STRATA = ("within_owner", "across_same_material", "across_different_material", "smooth_to_textured")
ARMS = {"rgb": (1, 0, 0), "rgb_depth": (1, 1, 0),
        "rgb_normals": (1, 0, 1), "rgb_depth_normals": (1, 1, 1)}
NEIGHBOR_SLICES = ((np.s_[:, :-1], np.s_[:, 1:]), (np.s_[:-1, :], np.s_[1:, :]))
TRAIN_SAMPLES_PER_CLASS_PER_FRAME = 768
SEED = 17
UPDATES = 160
TRAIN_BOUNDARY_FALSE_JOIN = 0.05


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def receipt(cache, snapshot, model_sha):
    path = cache / "receipt.json"
    data = read(path)
    if data["snapshot_sha256"] != digest(snapshot) or data["model_sha256"] != model_sha:
        raise ValueError(f"Unexpected cached fields: {cache}")
    rows = {item["id"]: item for item in data["frames"]}
    if rows.keys() != {item["id"] for item in read(snapshot)["frames"]} or len(rows) != len(data["frames"]):
        raise ValueError(f"Field cache does not cover exactly its snapshot: {cache}")
    return rows, digest(path)


def private_field(folder, entry, key, expected_rgb):
    path = folder / f'{entry["id"]}.npz'
    if entry["rgb_sha256"] != expected_rgb or digest(path) != entry[f"{key}_sha256"]:
        raise ValueError(f"Unexpected cached field bytes: {path}")
    with np.load(path, allow_pickle=False) as data:
        field = data["value"]
    if not np.isfinite(field).all():
        raise ValueError(f"Nonfinite frozen field: {path}")
    return field


def fields(root, entry, get_maps):
    rgb = root / "frames" / entry["id"] / "rgb.png"
    with Image.open(rgb) as image:
        size = image.size
        color = np.asarray(image.convert("RGB"), dtype=np.float32)[OFFSET::STRIDE, OFFSET::STRIDE] / 255
    normal, depth = get_maps(entry["id"], digest(rgb), size)
    if normal.shape != color.shape or depth.shape != color.shape[:2]:
        raise ValueError(f"Mismatched native sample grids: {rgb}")
    normal = normal / np.maximum(np.linalg.norm(normal, axis=-1, keepdims=True), 1e-8)
    span = float(np.quantile(depth, 0.95) - np.quantile(depth, 0.05))
    if span < 1e-8:
        raise ValueError(f"Degenerate relative depth field: {rgb}")
    return color, depth / span, normal


def source_pair_features(color, depth, normal):
    return [np.stack((np.log1p(50 * np.abs(color[a] - color[b]).mean(-1)),
                      np.log1p(100 * np.abs(depth[a] - depth[b])),
                      np.log1p(40 * (1 - np.clip((normal[a] * normal[b]).sum(-1), -1, 1)))), axis=-1)
            for a, b in NEIGHBOR_SLICES]


def pair_data(root, entry, split, get_maps):
    features = source_pair_features(*fields(root, entry, get_maps))
    # Source feature calculation is complete before opening the reference rasters.
    rgb, owners, visible = frame(root, entry, split)
    labels = read(rgb.parent / "labels.json")
    sampled = owners[OFFSET::STRIDE, OFFSET::STRIDE]
    normals = np.zeros((int(owners.max()) + 1, 3), dtype=np.float64)
    offset = np.zeros(len(normals), dtype=np.float64)
    face_to_block = np.zeros(len(normals), dtype=np.int64)
    face_to_material = np.zeros(len(normals), dtype=np.int64)
    texture = np.zeros(len(normals), dtype=np.int8)
    material_indices = {material: index for index, material in enumerate(sorted(
        {block["block_id"] for block in visible.values()}))}
    for face_id, block in visible.items():
        face_to_block[face_id] = block["id"]
        face_to_material[face_id] = material_indices[block["block_id"]]
        texture[face_id] = {"smooth": 1, "textured": 2, "other": 0}[texture_group(block["block_id"])]
    for face in labels["faces"]:
        index = face["id"]
        if 0 < index < len(normals):
            normals[index] = face["normal_world"]
            offset[index] = normals[index] @ face["corners_world"][0]
    x_parts, y_parts, strata = [], [], []
    for (a, b), feats in zip(NEIGHBOR_SLICES, features, strict=True):
        left, right = sampled[a], sampled[b]
        valid = (left > 0) & (right > 0)
        left, right = left[valid], right[valid]
        parallel = (normals[left] == normals[right]).all(-1)
        same = parallel & np.isclose(offset[left], offset[right], atol=1e-7, rtol=0)
        y_parts.append(np.where(same, 0, np.where(parallel, 2, 1)))
        x_parts.append(feats[valid])
        within = face_to_block[left] == face_to_block[right]
        material_match = face_to_material[left] == face_to_material[right]
        smooth_texture = ((texture[left] == 1) & (texture[right] == 2)) | ((texture[left] == 2) & (texture[right] == 1))
        strata.append(np.stack((same & within, same & ~within & material_match,
                                same & ~within & ~material_match, same & smooth_texture), axis=-1))
    return np.concatenate(x_parts), np.concatenate(y_parts), np.concatenate(strata)


def fit(root, entries, get_maps):
    rng = np.random.default_rng(SEED)
    x_frames, y_frames = [], []
    for entry in entries:
        features, labels, _ = pair_data(root, entry, "train", get_maps)
        buckets = [np.flatnonzero(labels == k) for k in range(len(CLASSES))]
        ix = np.concatenate([rng.choice(group, min(TRAIN_SAMPLES_PER_CLASS_PER_FRAME, len(group)), replace=False)
                             for group in buckets])
        x_frames.append(features[ix])
        y_frames.append(labels[ix])
    x = np.concatenate(x_frames)
    y = torch.from_numpy(np.concatenate(y_frames))
    mean, stdev = x.mean(0), x.std(0)
    x = torch.from_numpy((x - mean) / stdev)
    weights = (len(y) / (len(CLASSES) * torch.bincount(y))).to(torch.float32)
    results = {}
    for name, mask in ARMS.items():
        x_available = x * torch.tensor(mask)
        head = torch.nn.Linear(len(mask), len(CLASSES))
        torch.nn.init.zeros_(head.weight)
        torch.nn.init.zeros_(head.bias)
        optimizer = torch.optim.Adam(head.parameters(), lr=.035, weight_decay=.001)
        for _ in range(UPDATES):
            loss = F.cross_entropy(head(x_available), y, weight=weights)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        predicted_same = head(x_available).detach().softmax(-1).numpy()[:, 0]
        threshold = float(np.quantile(predicted_same[y.numpy() != 0], 1 - TRAIN_BOUNDARY_FALSE_JOIN, method="higher"))
        results[name] = dict(mask=list(mask), weights=head.weight.detach().tolist(), bias=head.bias.detach().tolist(),
                             threshold=threshold)
    return dict(mean=mean.tolist(), stdev=stdev.tolist(), heads=results, training_pairs=len(y),
                training_class_counts=torch.bincount(y).tolist())


def measure(scores, labels, cutoff, strata=None):
    groups = [scores[labels == k] for k in range(len(CLASSES))]
    result = dict(classes={name: dict(count=len(group), accepted_as_same=int((group > cutoff).sum()))
                           for name, group in zip(CLASSES, groups, strict=True)},
                  facing_change_auc=auc(groups[0], groups[1]), parallel_plane_change_auc=auc(groups[0], groups[2]))
    if strata is not None:
        result["same_plane_strata"] = {
            name: dict(count=int(mask.sum()), accepted_as_same=int((mask & (scores > cutoff)).sum()))
            for name, mask in zip(PLANE_STRATA, strata.T, strict=True)}
    return result


def same_plane_probability(x, trained, head):
    standardized = (x - trained["mean"]) / trained["stdev"]
    logits = (standardized * head["mask"]) @ np.asarray(head["weights"]).T + head["bias"]
    logits -= logits.max(axis=-1, keepdims=True)
    exp = np.exp(logits)
    return exp[..., 0] / exp.sum(axis=-1)


def evaluate(root, entries, split, get_maps, trained):
    rows = []
    pooled = {name: [] for name in ARMS}
    all_labels = []
    all_strata = []
    for entry in entries:
        x, labels, strata = pair_data(root, entry, split, get_maps)
        all_labels.append(labels)
        all_strata.append(strata)
        results = {}
        for name, head in trained["heads"].items():
            same = same_plane_probability(x, trained, head)
            pooled[name].append(same)
            results[name] = measure(same, labels, head["threshold"], strata)
        rows.append(dict(id=entry["id"], family=entry["family"], arms=results))
    labels = np.concatenate(all_labels)
    strata = np.concatenate(all_strata)
    return dict(frames=rows, arms={name: measure(np.concatenate(values), labels, trained["heads"][name]["threshold"], strata)
                                  for name, values in pooled.items()})


def run(args):
    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    manifests = {name: read(getattr(args, name)) for name in ("train", "primary", "secondary")}
    families = [{row["family"] for row in manifest["frames"]} for manifest in manifests.values()]
    if sum(map(len, families)) != len(set.union(*families)):
        raise ValueError("Training and development families must be disjoint")
    if [manifest["producer_split"] for manifest in manifests.values()] != ["train", "train", "validation"]:
        raise ValueError("Use the frozen nonsealed training and development cohorts")
    provenance = {key: digest(getattr(args, key)) for key in manifests}

    def private_maps(name):
        snapshot = getattr(args, name)
        normal_cache, depth_cache = getattr(args, name + "_normals"), getattr(args, name + "_depth")
        n_rows, provenance[name + "_normal_receipt"] = receipt(normal_cache, snapshot, NORMAL_SHA256)
        d_rows, provenance[name + "_depth_receipt"] = receipt(depth_cache, snapshot, DEPTH_SHA256)

        def load(identifier, rgb_sha, size):
            normal = private_field(normal_cache, n_rows[identifier], "normal", rgb_sha)
            depth = sampled_field(private_field(depth_cache, d_rows[identifier], "depth", rgb_sha), size)
            return normal, depth

        return load

    def load_primary(identifier, rgb_sha, size):
        folder = args.primary_replay / identifier / "build/fields"
        packet = read(folder / "receipt.json")
        if (packet["source_sha256"], packet["model_sha256"]) != (
                rgb_sha, {"normal": NORMAL_SHA256, "depth": DEPTH_SHA256}):
            raise ValueError(f"Primary field differs: {identifier}")
        provenance[identifier] = digest(folder / "receipt.json")
        field = load_field(folder, packet, "normal")
        normal = np.stack([sampled_field(field[..., k], size) for k in range(3)], axis=-1)
        return normal, sampled_field(load_field(folder, packet, "depth"), size)

    trained = fit(args.root, manifests["train"]["frames"], private_maps("train"))
    return dict(scope="Reference-visible adjacent pixels define classes for fitting and evaluation. "
                      "During scoring models consume RGB and optional frozen source-only maps. "
                      "These scores are conditional on both samples having visible face labels, and do not "
                      "measure surface proposal or final block placement accuracy.",
                provenance=provenance, evaluator_sha256=digest(Path(__file__)), seed=SEED, updates=UPDATES,
                boundary_false_join_target=TRAIN_BOUNDARY_FALSE_JOIN, training=trained,
                folds={"primary": evaluate(args.root, manifests["primary"]["frames"], "train", load_primary, trained),
                       "secondary": evaluate(args.root, manifests["secondary"]["frames"], "validation",
                                             private_maps("secondary"), trained)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "train", "primary", "secondary", "train-depth", "secondary-depth", "train-normals",
                "secondary-normals", "primary-replay", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    contents = json.dumps(run(args), indent=2, allow_nan=False)
    with args.out.open("x", encoding="utf-8") as output:
        output.write(contents + "\n")


if __name__ == "__main__":
    main()
