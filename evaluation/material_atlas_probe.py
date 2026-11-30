"""Compare Java 26.3 atlas templates and learned material scores on reference faces."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image
import torch

from training.dataset import digest, frame
from unrenderer.native import NativeReader, native_rgb


VALIDATION_SHA256 = "84340e2333010960571e0a7ed7e9455748eed20b042b78c773e73b19800ac194"
GRID = 12
SHORTLIST = 64
MIN_GRID_SAMPLES = 6
GAIN_BOUNDS = (0.28, 2.2)
GAIN_PENALTY = 0.02
TOP_K = 5


def describe(rgb):
    return np.r_[rgb.mean(axis=0), 0.5 * rgb.std(axis=0)]


def exposure_error(signal, correlation, energy, channels):
    gain = np.clip(correlation / np.maximum(energy, 1e-8), *GAIN_BOUNDS)
    return ((signal - 2 * gain * correlation + gain**2 * energy) / channels
            + GAIN_PENALTY * np.log(gain)**2)


def load_atlas(directory, vocabulary):
    metadata = directory / "atlas.json"
    info = json.loads(metadata.read_text(encoding="utf-8"))
    png = directory / info["atlas"]
    if info["version"] != "26.3" or digest(png) != info["atlas_sha256"]:
        raise ValueError("Expected a matching cached Java 26.3 atlas and PNG")
    descriptors, templates, mappings = [], [], []
    with Image.open(png) as atlas:
        for entry in sorted(info["textures"], key=lambda item: item["id"]):
            if not entry["face_blocks"]:
                continue
            x, y, width, height = entry["rect"]
            crop = atlas.crop((x, y, x + width, y + height)).convert("RGBA")
            art = np.asarray(crop.resize((GRID, GRID), Image.Resampling.BOX), dtype=np.float32) / 255
            opaque = art[..., 3] >= 0.5
            if not opaque.any():
                continue
            descriptors.append(describe(art[opaque, :3]))
            variants = [np.rot90(texture, turn) for texture in (art, art[:, ::-1]) for turn in range(4)]
            templates.append(variants)
            mappings.append(frozenset(entry["face_blocks"]))
    closed = [ids & vocabulary for ids in mappings]
    return Atlas(np.asarray(descriptors), np.asarray(templates).reshape(-1, 8, GRID * GRID, 4),
                 {"atlas_open": mappings, "atlas_closed": closed},
                 dict(metadata_sha256=digest(metadata), png_sha256=info["atlas_sha256"],
                      client_sha256=info["recipe"]["client_sha256"]))


class Atlas:
    def __init__(self, descriptors, templates, catalogs, receipt):
        self.descriptors = descriptors
        self.energy = (descriptors**2).sum(axis=1)
        self.templates = templates
        self.catalogs = catalogs
        self.eligible = {arm: np.flatnonzero([bool(ids) for ids in rows]) for arm, rows in catalogs.items()}
        self.support = {arm: frozenset().union(*rows) for arm, rows in catalogs.items()}
        self.receipt = receipt

    def rank(self, native_rgb_pixels, samples, kept):
        rankings, scores = self.rank_with_scores(native_rgb_pixels, samples, kept)
        return rankings, {arm: values.keys() for arm, values in scores.items()}

    def rank_with_scores(self, native_rgb_pixels, samples, kept):
        """Return the pinned top-five ranks and their retrieved material errors."""
        descriptor = describe(native_rgb_pixels)
        rough = exposure_error((descriptor**2).sum(), self.descriptors @ descriptor, self.energy, len(descriptor))
        shortlist = {arm: indices[np.argsort(rough[indices], kind="stable")[:SHORTLIST]]
                     for arm, indices in self.eligible.items()}
        candidates = np.unique(np.concatenate(list(shortlist.values())))
        scores = rough.copy()
        if len(samples) >= MIN_GRID_SAMPLES:
            templates = self.templates[candidates][:, :, kept, :]
            color = templates[..., :3]
            alpha = templates[..., 3]
            signal = np.einsum("cvs,s->cv", alpha, (samples**2).sum(axis=1))
            correlation = np.einsum("cvs,cvsp,sp->cv", alpha, color, samples)
            energy = np.einsum("cvs,cvsp,cvsp->cv", alpha, color, color)
            channels = np.maximum(3 * alpha.sum(axis=-1), 1e-8)
            errors = exposure_error(signal, correlation, energy, channels)
            errors += 0.10 * (1 - alpha.mean(axis=-1))
            scores[candidates] = errors.min(axis=1) + 0.25 * rough[candidates]
        rankings, retrieved = {}, {}
        for arm, indices in shortlist.items():
            best_scores = {}
            for index in indices:
                for material in self.catalogs[arm][index]:
                    best_scores[material] = min(best_scores.get(material, np.inf), float(scores[index]))
            rankings[arm] = sorted(best_scores, key=lambda material: (best_scores[material], material))[:TOP_K]
            retrieved[arm] = best_scores
        return rankings, retrieved


def square_coordinates():
    centers = (np.arange(GRID) + 0.5) / GRID
    x, y = np.meshgrid(centers, centers)
    return np.stack((x.ravel(), y.ravel(), np.ones(GRID * GRID)), axis=0)


UNIT_CORNERS = np.array([[0, 0], [1, 0], [1, 1], [0, 1]])
GRID_COORDINATES = square_coordinates()


def quad_samples(rgb, owners, face_id, corners):
    # Fit unit-square to native screenshot homography. Reference pixels are at x+.5,y+.5.
    center = corners.mean(axis=0)
    relative = corners - center
    basis = np.c_[UNIT_CORNERS, np.ones(4)]
    system = np.zeros((8, 8))
    system[:4, :3], system[4:, 3:6] = basis, basis
    system[:4, 6:] = -relative[:, 0, None] * UNIT_CORNERS
    system[4:, 6:] = -relative[:, 1, None] * UNIT_CORNERS
    try:
        transform = np.r_[np.linalg.solve(system, relative.T.ravel()), 1].reshape(3, 3)
    except np.linalg.LinAlgError:
        return np.empty((0, 3), dtype=np.float32), np.zeros(GRID * GRID, dtype=bool)
    points = (transform @ GRID_COORDINATES).T
    valid = np.abs(points[:, 2]) > 1e-9
    xy = points[:, :2] / np.where(valid, points[:, 2], 1)[:, None] + center
    valid &= ((xy >= 0) & (xy < owners.shape[::-1])).all(axis=1)
    x, y = np.floor(xy[valid]).astype(int).T
    owned = owners[y, x] == face_id
    valid[valid] = owned
    return rgb[y[owned], x[owned]], valid


def pixel_groups(owners):
    # One row per native screenshot pixel. Group it once for atlas and model pooling.
    y, x = np.nonzero(owners)
    ids = owners[y, x]
    order = np.argsort(ids, kind="stable")
    ids = ids[order]
    unique, starts = np.unique(ids, return_index=True)
    boundary = np.r_[starts, len(ids)]
    for index, face_id in enumerate(unique):
        indices = order[boundary[index]:boundary[index + 1]]
        yield int(face_id), y[indices], x[indices]


def learned_ranking(probabilities, vocabulary, y, x):
    width = probabilities.shape[1]
    patches = (y // 4) * width + x // 4
    indices, weights = np.unique(patches, return_counts=True)
    votes = (probabilities.reshape(-1, len(vocabulary))[indices] * weights[:, None]).sum(axis=0)
    return sorted(vocabulary, key=lambda name: (-votes[vocabulary[name]], name))[:TOP_K]


def add_counts(counts, truth, rankings, retrieved, coverage, rectified):
    counts["faces"] += 1
    counts["rectified"] += rectified
    for arm, ranking in rankings.items():
        winner = ranking[:1] == [truth]
        counts[f"{arm}_catalog"] += truth in coverage[arm]
        counts[f"{arm}_top1"] += winner
        counts[f"{arm}_top5"] += truth in ranking
        if arm in retrieved:
            counts[f"{arm}_shortlist"] += truth in retrieved[arm]
            learned_winner = rankings["learned"][:1] == [truth]
            counts[f"{arm}_only_top1"] += winner and not learned_winner
            counts[f"learned_only_top1_vs_{arm}"] += learned_winner and not winner


@torch.inference_mode()
def score(root, snapshot, checkpoint, atlas_directory):
    if digest(snapshot) != VALIDATION_SHA256:
        raise ValueError("This probe requires the frozen 16-frame pilot-01 validation manifest")
    torch.set_num_threads(1)
    saved = torch.load(checkpoint, weights_only=True, map_location="cpu")
    if saved["version"] not in (2, 3):
        raise ValueError("Expected a native reader checkpoint")
    materials = {name: index for index, name in enumerate(saved["materials"])}
    model = NativeReader(len(materials), saved.get("coordinate_sizes"))
    model.load_state_dict(saved["weights"])
    model.eval()
    atlas = load_atlas(atlas_directory, materials.keys())
    coverage = {"learned": materials, **atlas.support}
    counts = defaultdict(Counter)
    timing = Counter()
    frames = []
    for entry in json.loads(snapshot.read_text(encoding="utf-8"))["frames"]:
        start = perf_counter()
        path, owners, visible = frame(root, entry, "validation")
        labels = json.loads((path.parent / "labels.json").read_text(encoding="utf-8"))
        receipt = json.loads((path.parent / "frame.json").read_text(encoding="utf-8"))
        if receipt["client_sha256"] != atlas.receipt["client_sha256"]:
            raise ValueError("Capture and atlas use different Java clients")
        by_id = {face["id"]: face for face in labels["faces"]}
        tensor = native_rgb(path)
        rgb = tensor.permute(1, 2, 0).numpy()
        if tuple(rgb.shape[:2][::-1]) != tuple(4 * size for size in saved["size"]):
            raise ValueError("Capture is outside the native reader checkpoint's image dimensions")
        timing["read_and_verify"] += perf_counter() - start
        start = perf_counter()
        logits = model(tensor[None])[0][0]
        probabilities = logits.softmax(dim=0)[1:].permute(1, 2, 0).contiguous().numpy()
        timing["learned_forward"] += perf_counter() - start
        frame_counts = Counter()
        for face_id, y, x in pixel_groups(owners):
            face = by_id[face_id]
            if len(y) != face["visible_pixels"]:
                raise ValueError("Owner pixels differ from the reference face receipt")
            start = perf_counter()
            learned = learned_ranking(probabilities, materials, y, x)
            timing["learned_face_pooling"] += perf_counter() - start
            start = perf_counter()
            samples, kept = quad_samples(rgb, owners, face_id, np.asarray(face["corners_px"]))
            rankings, retrieved = atlas.rank(rgb[y, x], samples, kept)
            timing["atlas_face_matching"] += perf_counter() - start
            block = visible[face_id]
            truth = block["block_id"]
            geometry = "full_cube" if block["geometry_kind"] == "full_cube" else "decorative"
            area = "1-63" if len(y) < 64 else "64-255" if len(y) < 256 else "256+"
            cohorts = ["all", geometry, f"pixels/{area}", f"{geometry}/{area}", f"family/{entry['family']}"]
            if truth in atlas.support["atlas_closed"]:
                cohorts.append("shared_catalog")
            if truth not in materials and truth in atlas.support["atlas_open"]:
                cohorts.append("open_atlas_only_catalog")
            rectified = len(samples) >= MIN_GRID_SAMPLES
            rankings["learned"] = learned
            for cohort in [frame_counts, *(counts[name] for name in cohorts)]:
                add_counts(cohort, truth, rankings, retrieved, coverage, rectified)
        frames.append(dict(id=entry["id"], family=entry["family"], sha256=entry["frame_sha256"], counts=frame_counts))

    return dict(
        scope="Reference visible face owners and projected quads; classification only",
        denominator="Every visible reference face in all 16 frames; one vote per face",
        learned="Mean softmax posterior over owned native pixels, sampling 4x4 patch predictions. Background omitted from ranking.",
        atlas_open="Any model-face block ID in the vanilla atlas; no block-state or orientation filter",
        atlas_closed="Same atlas matcher restricted to IDs in the checkpoint vocabulary before shortlisting",
        atlas_limitations="Untinted full sprites, first animation frame, no model UV subrectangles; tied IDs sort lexically",
        configuration=dict(grid=GRID, rotations_and_reflections=8, min_grid_samples=MIN_GRID_SAMPLES,
                           shortlist_sprites=SHORTLIST, gain_bounds=GAIN_BOUNDS, gain_penalty=GAIN_PENALTY, top_k=TOP_K),
        candidate_catalog_sizes={arm: len(values) for arm, values in coverage.items()},
        snapshot_sha256=VALIDATION_SHA256, checkpoint_sha256=digest(checkpoint), atlas=atlas.receipt,
        scorer_sha256=digest(Path(__file__)), timing_seconds=timing, frames=frames, cohorts=dict(counts),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "snapshot", "checkpoint", "atlas", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Use a fresh report path")
    result = score(args.root, args.snapshot, args.checkpoint, args.atlas)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as output:
        json.dump(result, output, indent=2)
        output.write("\n")


if __name__ == "__main__":
    main()
