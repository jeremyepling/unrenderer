"""Measure three displayed chart crops against the matching development labels."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

from training.dataset import frame


CASES = (
    "hip-roof-03-v1-p0-near-frontal-noon",
    "open-belfry-03-v1-p0-near-frontal-noon",
    "cross-gable-00-v0-p0-near-frontal-noon",
)
UNIT_CORNERS = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], dtype=float)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def area(corners):
    x, y = corners.T
    return abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))) * 0.5


def inside(points, corners):
    edges = np.roll(corners, -1, axis=0) - corners
    offsets = points[:, None, :] - corners
    cross = edges[:, 0] * offsets[:, :, 1] - edges[:, 1] * offsets[:, :, 0]
    return (cross >= 0).all(axis=1) | (cross <= 0).all(axis=1)


def unit_coordinates(points, face):
    basis = np.c_[face, np.ones(4)]
    system = np.zeros((8, 8))
    system[:4, :3] = basis
    system[4:, 3:6] = basis
    system[:4, 6:] = -UNIT_CORNERS[:, 0, None] * face
    system[4:, 6:] = -UNIT_CORNERS[:, 1, None] * face
    transform = np.r_[np.linalg.solve(system, UNIT_CORNERS.T.ravel()), 1].reshape(3, 3)
    mapped = np.c_[points, np.ones(len(points))] @ transform.T
    return mapped[:, :2] / mapped[:, 2, None]


def corner_error(quad, face):
    permutations = (
        np.roll(order, index, axis=0)
        for order in (face, face[::-1])
        for index in range(4)
    )
    size = np.linalg.norm(np.roll(face, -1, axis=0) - face, axis=1).mean()
    return min(np.sqrt(((order - quad) ** 2).sum(axis=1).mean()) for order in permutations) / size


def audit(case, entry, review_case, receipt, dataset, run):
    name = case["frame"]
    source = next(item for item in receipt["frames"] if item["id"] == name)
    rank_path = run / "source" / f"{name}.json.gz"
    samples_path = run / "source" / f"{name}.npz"
    rank_hash = digest(rank_path)
    sample_hash = digest(samples_path)
    if rank_hash != source["source_rankings_sha256"] or sample_hash != source["sample_coordinates_sha256"]:
        raise ValueError(f"Saved chart inputs changed for {name}")
    with gzip.open(rank_path, "rt", encoding="utf-8") as stream:
        rank = json.loads(list(stream)[case["crop_index"]])
    with np.load(samples_path, allow_pickle=False) as data:
        quad = data["quad"][case["crop_index"]].astype(float)
        samples = data["xy"][case["crop_index"]]
    if rank["evidence_xy"] != case["evidence_xy"] or not np.array_equal(quad, case["source_quad"]):
        raise ValueError(f"Review panel provenance changed for {name}")
    if entry["split"] not in {"train", "validation"}:
        raise ValueError(f"Expected a development capture for {name}")
    rgb, owners, visible = frame(dataset, entry, entry["split"])
    labels = rgb.with_name("labels.json")
    owner_map = rgb.with_name("labels.npz")
    anchor_map = np.asarray(
        Image.fromarray(owners.astype(np.int32)).resize((360, 225), Image.Resampling.NEAREST)
    )
    x, y = rank["evidence_xy"]
    face_id = int(anchor_map[y, x])
    if visible[face_id]["xyz_world"] != case["exact_xyz"]:
        raise ValueError(f"Expected reviewed block at the saved evidence coordinate for {name}")
    reference = next(face for face in read(labels)["faces"] if face["id"] == face_id)
    face = np.array(reference["corners_px"], dtype=float)
    y, x = np.where(owners == face_id)
    visible_pixels = inside(np.c_[x + 0.5, y + 0.5], quad)
    kept = samples[(samples >= 0).all(axis=-1)]
    x, y = kept.T
    sample_faces = owners[y, x]
    exact_face = sample_faces == face_id
    block_faces = [
        fid for fid, block in visible.items() if block["xyz_world"] == case["exact_xyz"]
    ]
    true_uv = unit_coordinates(kept[exact_face] + 0.5, face)
    return {
        "case": name,
        "review_image": review_case["images"][0]["src"],
        "crop_index": case["crop_index"],
        "face_direction": reference["direction"],
        "true_corners_visible": sum(reference["corner_visible"]),
        "chart": rank["chart"]["id"],
        "chart_cell": rank["chart"]["uv"],
        "input_hashes": {
            "frame_receipt": entry["frame_sha256"],
            "projected_face_labels": digest(labels),
            "native_owner_map": digest(owner_map),
            "source_rankings": rank_hash,
            "source_samples": sample_hash,
        },
        "source_area_to_true_area": round(area(quad) / area(face), 6),
        "visible_target_pixels_in_quad": int(visible_pixels.sum()),
        "visible_target_pixels": int(visible_pixels.size),
        "exact_face_samples": int(exact_face.sum()),
        "exact_block_samples": int(np.isin(sample_faces, block_faces).sum()),
        "retained_samples": len(kept),
        "nominal_samples": len(samples),
        "normalized_corner_rms": round(corner_error(quad, face), 6),
        "quad_unit_corners": unit_coordinates(quad, face).round(6).tolist(),
        "exact_sample_unit_bounds": [true_uv.min(axis=0).round(6).tolist(), true_uv.max(axis=0).round(6).tolist()],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--panel", required=True, type=Path)
    args = parser.parse_args()
    receipt_path = args.run / "source-receipt.json"
    receipt = read(receipt_path)
    if receipt["label_access"] or not receipt["complete"] or digest(args.panel) != receipt["panel_sha256"]:
        raise ValueError("Expected the complete source-only run and its original geometry panel")
    manifest_path = Path(__file__).parents[1] / "rounds" / "texture-ruler-and-openings" / "review.json"
    manifest = read(manifest_path)
    examples_path = args.run / "material-panels" / "examples.json"
    examples = {case["frame"]: case for case in read(examples_path)["examples"]}
    entries = {entry["id"]: entry for entry in read(args.panel)["frames"]}
    cases = {case["id"]: case for case in manifest["cases"]}
    report = {
        "review_source_revision": manifest["sourceRevision"],
        "review_manifest_sha256": digest(manifest_path),
        "source_receipt_sha256": digest(receipt_path),
        "material_examples_sha256": digest(examples_path),
        "geometry_panel_sha256": digest(args.panel),
        "cases": [
            audit(examples[name], entries[name], cases[name], receipt, args.dataset, args.run)
            for name in CASES
        ],
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
