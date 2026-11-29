"""Compare archived source-only inverse depth with learned center-depth ordering."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from training.dataset import digest, frame
from unrenderer.camera_relative import load_reader, predict_maps


GAPS = (0.5, 1.0, 2.0)


def owner_depths(sampled, visible, camera, camera_depth, inverse_field):
    ids = np.zeros(int(sampled.max()) + 1, dtype=np.int64)
    blocks = {}
    for face, block in visible.items():
        ids[face] = block["id"]
        blocks[block["id"]] = block
    owners = ids[sampled]
    foreground = owners > 0
    ordered = np.argsort(owners[foreground], kind="stable")
    block_ids, starts = np.unique(owners[foreground][ordered], return_index=True)
    limits = list(zip(starts, np.r_[starts[1:], len(ordered)]))

    def medians(values):
        samples = values[foreground][ordered]
        return np.array([np.median(samples[a:b]) for a, b in limits])

    centers = np.array([blocks[i]["xyz_world"] for i in block_ids]) + 0.5
    reference = (centers - camera["eye_world"]) @ camera["world_to_camera_rotation"][2]
    return reference, medians(camera_depth), medians(inverse_field)


def rank_metrics(truth, prediction):
    left, right = np.triu_indices(len(truth), k=1)
    distance = truth[left] - truth[right]
    order = prediction[left] - prediction[right]
    return {
        str(gap): dict(pairs=int(mask.sum()),
                       correct=int((mask & (distance * order > 0)).sum()),
                       tied=int((mask & (order == 0)).sum()))
        for gap in GAPS
        for mask in [np.abs(distance) >= gap]
    }


def metric_error(truth, predicted):
    error = np.abs(truth - predicted)
    return dict(owners=len(truth), valid=int(np.isfinite(predicted).sum()),
                within_half_block=int((error <= .5).sum()),
                median_error_blocks=float(np.median(error[np.isfinite(error)]))
                if np.isfinite(error).any() else None)


def analyze(root, development, checkpoint, legacy_run, limit):
    torch.set_num_threads(1)
    model, saved = load_reader(checkpoint)
    rows = []
    entries = json.loads(development.read_text())["frames"]
    for entry in entries[:limit]:
        rgb, owners, visible = frame(root, entry, "train")
        fields = legacy_run / entry["id"] / "build/fields"
        receipt = json.loads((fields/"receipt.json").read_text())
        depth_file = fields / "depth.npz"
        if receipt["source_sha256"] != digest(rgb) or receipt["fields_sha256"]["depth"] != digest(depth_file):
            raise ValueError(f"Archived field differs from source or receipt: {entry['id']}")
        with np.load(depth_file, allow_pickle=False) as data:
            resized = Image.fromarray(data["value"]).resize((1440, 900), Image.Resampling.BILINEAR)
        inverse = np.asarray(resized)[2::4, 2::4]
        camera = json.loads((rgb.parent/"labels.json").read_text())["camera"]
        camera_depth = predict_maps(rgb, model, saved)["votes"][..., 2]
        target, learned, archived = owner_depths(owners[2::4, 2::4], visible, camera,
                                                camera_depth, inverse)
        design = np.column_stack((archived, np.ones_like(archived)))
        slope, intercept = np.linalg.lstsq(design, 1 / target, rcond=None)[0]
        reciprocal = slope * archived + intercept
        fitted = 1 / np.where(reciprocal > 0, reciprocal, np.nan)
        rows.append(dict(
            id=entry["id"], family=entry["family"], depth_field_sha256=digest(depth_file),
            learned_rank=rank_metrics(target, learned),
            legacy_rank=rank_metrics(target, -archived),
            learned_metric=metric_error(target, learned),
            legacy_oracle_affine_metric=metric_error(target, fitted),
            legacy_oracle_slope=float(slope)))
    return dict(development_sha256=digest(development), checkpoint_sha256=digest(checkpoint),
                scope="True owner medians score each field. Legacy metric fit uses reference depths per image "
                      "and is diagnostic. Relative rankings use raw predictions.",
                frames=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "development", "checkpoint", "legacy-run", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    result = analyze(args.root, args.development, args.checkpoint, args.legacy_run, args.limit)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as file:
        json.dump(result, file, indent=2, allow_nan=False)
        file.write("\n")
