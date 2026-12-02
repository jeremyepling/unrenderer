"""Match materials on a frozen V2 panel using reference face geometry and first-hit ownership."""

import argparse
from collections import Counter, defaultdict, deque
import hashlib
import json
from pathlib import Path
import sys
from time import perf_counter
from zipfile import ZipFile

import numpy as np
from PIL import Image, ImageDraw
import torch


REPO = Path(__file__).resolve().parents[2]
WORKSPACE = REPO.parents[1]
ARCHIVE = WORKSPACE / "unrenderer-worktrees/combined-material-cues"
PRODUCER = WORKSPACE / "unrenderer-dataset-creation-worktrees/realistic-build-review"
sys.path[:0] = [str(ARCHIVE), str(ARCHIVE / "src"), str(ARCHIVE / "experiments/product-pattern-and-openings"),
                str(PRODUCER)]

import training

training.__path__.append(str(PRODUCER / "training"))

from training.decorative_labels import NEAR_PLANE, NORMALS, VanillaModels, face_uv, model_face
from material_rank import GRID, PatternAtlas, TEXTURED_THRESHOLD
from material_track import sample_chart_cells

sys.path.insert(0, str(REPO / "experiments/realistic-v2-pilot"))
from evaluate import TIERS, reference_shape


SEED = "v2-correct-face-20261202"
CAP = 30
MIN_OWNED = 12
MIN_COVERAGE = .75
ASSETS = "4508d006323f24fa02876310c192d739af56516eb259000ac50f0909a68c9a2d"
SOURCE_CHECKPOINT = "be56fc5b7698c44c0f3e5329cb382dc513f45aa1ae8be92c106bfdb1a9709810"
FROZEN_VALIDATION = "6487bd819bb9705133a01846f69f33dbb6262fcc89665f8e88044a2086349f1a"
ATLAS = WORKSPACE / "workspace/artifacts/reconstruction-fixtures/floating-front-100-v1-java26.3/atlas"
CHECKPOINT = WORKSPACE / "unrenderer-worktrees/camera-relative/runs/camera-pilot/baseline.pt"
AXIS = (np.arange(GRID) + .5) / GRID
UV_GRID = np.stack(np.meshgrid(AXIS, AXIS), axis=-1).reshape(-1, 2)
POLICIES = ("closed", "open", "closed_guard", "open_guard")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def read_checked(path, expected=None):
    data = path.read_bytes()
    if expected is not None and digest(data) != expected:
        raise ValueError(f"Frozen input hash differs: {path}")
    return data


def read(path, expected=None):
    return json.loads(read_checked(path, expected))


def write(path, record):
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    pending.replace(path)


class ModelsWithUV(VanillaModels):
    """Recover opaque face UVs alongside the producer's already evaluated quads."""

    def resolve(self, row):
        key = row["block_id"], row["state"]
        if key in self.geometry:
            return self.geometry[key]
        states = self.document("blockstates", row["block_id"])
        variants = states.get("variants", {})
        self.weighted_rotation = any(isinstance(spec, list) for spec in variants.values())
        return super().resolve(row)

    def quads(self, spec, *, skip_grass_overlay=False):
        _, elements = self.model(spec["model"])
        uvs = []
        for element in elements:
            low, high = np.array([element["from"], element["to"]], dtype=float) / 16
            for direction, face in element["faces"].items():
                normal = NORMALS[direction]
                if skip_grass_overlay and face["texture"] == "#overlay":
                    continue
                if np.count_nonzero((high > low) & (normal == 0)) < 2:
                    continue
                uv = face_uv(model_face(low, high, normal), low, high, direction, face)
                full_texture = np.allclose(uv.min(0), 0) and np.allclose(uv.max(0), 1)
                unchanged_side = (not element.get("rotation", {}).get("angle", 0)
                                  and not spec.get("x") and direction not in ("up", "down"))
                if spec.get("uvlock") and not unchanged_side and not full_texture:
                    uv = None
                uvs.append(uv)
        for quad, uv in zip(super().quads(spec, skip_grass_overlay=skip_grass_overlay), uvs, strict=True):
            if (self.weighted_rotation and quad.alpha is None and uv is not None
                    and np.allclose(uv.min(0), 0) and np.allclose(uv.max(0), 1)):
                low, high = np.zeros(3), np.ones(3)
                canonical = model_face(low, high, NORMALS[quad.direction])
                if {tuple(q) for q in np.round(quad.corners, 7)} == {tuple(q) for q in canonical}:
                    # A randomized quarter-turn of the whole tile preserves its UV extent.
                    # Matchers already test every dihedral orientation.
                    yield quad._replace(corners=canonical, uv=face_uv(canonical, low, high, quad.direction, {}))
                    continue
            yield quad._replace(uv=quad.uv if quad.uv is not None else uv)


def read_frame(root, entry):
    folder = root / "frames" / entry["id"]
    receipt = read(folder / "frame.json", entry["frame_sha256"])
    if (receipt["id"], receipt["family"], receipt["split"]) != (entry["id"], entry["family"], "validation"):
        raise ValueError(f"Not an admitted validation frame: {entry['id']}")
    files = receipt["files"]
    labels = read(folder / "labels.json", files["labels.json"])
    native = read(folder / "world-readback.json", files["world-readback.json"])
    offsets = {(b["x"], b["y"], b["z"]): b["model_offset"] for b in native}
    read_checked(folder / "labels.npz", files["labels.npz"])
    with np.load(folder / "labels.npz", allow_pickle=False) as maps:
        owners = maps["face_id"]
    if owners.shape != tuple(reversed(labels["camera"]["image_size"])):
        raise ValueError(f"Face raster and camera dimensions differ: {entry['id']}")
    return folder, receipt, labels, offsets, owners


def exact_quad(block, face, offsets, models):
    point = tuple(block["xyz_world"])
    local = np.asarray(face["corners_world"]) - point - offsets[point]
    try:
        model = models.resolve(block)
    except (ValueError, KeyError, np.linalg.LinAlgError):
        return None, "unresolved_model_uv"
    candidates = []
    for quad in model.quads:
        if quad.direction != face["direction"]:
            continue
        difference = np.max(np.abs(local[:, None] - quad.corners[None]), axis=2)
        order = np.argmin(difference, axis=1)
        if len(set(order)) == 4 and np.max(difference[np.arange(4), order]) < 1e-6:
            candidates.append(quad._replace(uv=quad.uv[order] if quad.uv is not None else None))
    if not candidates:
        return None, "no_matching_model_quad"
    if any(q.uv is None for q in candidates):
        return None, "unresolved_uv_lock"
    uv = candidates[0].uv
    if any(not np.allclose(q.uv, uv) or not np.array_equal(q.alpha, candidates[0].alpha) for q in candidates):
        return None, "ambiguous_model_quad"
    return candidates[0], None


def exact_crop(block, face, camera, offsets, owners, models):
    if face["visible_pixels"] < MIN_OWNED:
        return None, "too_few_visible_native_pixels"
    quad, reason = exact_quad(block, face, offsets, models)
    if quad is None:
        return None, reason
    world = np.asarray(face["corners_world"])
    homogeneous = world @ camera[:, :3].T + camera[:, 3]
    if homogeneous[:, 2].min() < NEAR_PLANE:
        return None, "near_plane_clipped_quad"
    native_corners = homogeneous[:, :2] / homogeneous[:, 2:]
    if np.max(np.abs(native_corners - face["corners_px"])) > 1e-4:
        raise ValueError(f"Label corners and camera projection disagree for face {face['id']}")
    uv = quad.uv
    uv0, uv1 = uv.min(0), uv.max(0)
    if np.any(uv0 < -1e-6) or np.any(uv1 > 1 + 1e-6):
        return None, "outside_unit_texture"
    valid_uv = ((UV_GRID >= uv0) & (UV_GRID < uv1)).all(1)
    if quad.alpha is not None:
        height, width = quad.alpha.shape
        sx, sy = (UV_GRID * (width, height)).astype(int).T
        valid_uv &= quad.alpha[sy, sx]
    if valid_uv.sum() < MIN_OWNED:
        return None, "too_few_opaque_uv_cells"
    basis = (uv[[1, 3]] - uv[0]).T
    if abs(np.linalg.det(basis)) < 1e-8:
        return None, "degenerate_uv"
    ab = (UV_GRID[valid_uv] - uv[0]) @ np.linalg.inv(basis).T
    projected = homogeneous[0] + ab @ (homogeneous[[1, 3]] - homogeneous[0])
    if not np.allclose(homogeneous[2], homogeneous[1] + homogeneous[3] - homogeneous[0], atol=1e-5):
        return None, "non_parallelogram"
    xy = np.floor(projected[:, :2] / projected[:, 2:]).astype(int)
    height, width = owners.shape
    in_frame = ((xy >= 0) & (xy < (width, height))).all(1)
    if in_frame.sum() < MIN_OWNED:
        return None, "too_few_in_frame_uv_cells"
    x, y = xy[in_frame].T
    owned = owners[y, x] == face["id"]
    if owned.sum() / in_frame.sum() < MIN_COVERAGE:
        return None, "insufficient_first_hit_ownership"
    selected = xy[in_frame][owned]
    if len(np.unique(selected, axis=0)) < MIN_OWNED:
        return None, "too_few_distinct_owned_pixels"
    keep = np.zeros(len(UV_GRID), dtype=bool)
    keep[np.flatnonzero(valid_uv)[in_frame][owned]] = True
    return dict(points=selected.tolist(), mask=np.flatnonzero(keep).tolist(),
                uv=[uv0.tolist(), uv1.tolist()], opaque_cells=int(valid_uv.sum()),
                in_frame_cells=int(in_frame.sum())), None


def rank_key(*parts):
    return digest(repr((SEED, *parts)).encode())


def round_robin(groups):
    queue = deque(iter(groups[key]) for key in sorted(groups))
    while queue:
        items = queue.popleft()
        item = next(items, None)
        if item is not None:
            yield item
            queue.append(items)


def inventory(root, entries, models):
    counts = defaultdict(Counter)
    unique = defaultdict(dict)
    input_proofs = {}
    for entry in entries:
        _, record, labels, offsets, owners = read_frame(root, entry)
        name, family, tier = entry["id"], entry["family"], record["tier"]
        input_proofs[name] = {key: record["files"][key] for key in
                              ("rgb.png", "labels.json", "labels.npz", "world-readback.json")}
        camera = np.asarray(labels["camera"]["world_to_pixel_homogeneous"])
        faces = defaultdict(list)
        for face in labels["faces"]:
            faces[face["block"]].append(face)
        for block in labels["blocks"]:
            shape, material = reference_shape(block), block["block_id"]
            count = counts[tier, shape]
            count["visible_block_observations"] += 1
            choices = faces[block["id"]]
            count["visible_face_observations"] += len(choices)
            face = min(choices, key=lambda f: (-f["visible_pixels"], f["id"]))
            # Freeze one representative per visible block before testing crop eligibility.
            crop, reason = exact_crop(block, face, camera, offsets, owners, models)
            if crop is None:
                count[reason] += 1
                continue
            count["eligible_representatives"] += 1
            coordinate = tuple(block["xyz_local"])
            key = rank_key(name, coordinate, face["id"])
            lookup = unique[family, tier]
            if coordinate not in lookup or key < lookup[coordinate]["key"]:
                lookup[coordinate] = dict(id=name, tier=tier, family=family, face_id=face["id"],
                                          block_xyz=block["xyz_world"], material=material, shape=shape,
                                          state=block["state"], direction=face["direction"],
                                          key=key, corners=face["corners_px"], **crop)
    sample = []
    for (family, tier), by_coordinate in sorted(unique.items()):
        shape_material = defaultdict(lambda: defaultdict(list))
        for row in sorted(by_coordinate.values(), key=lambda r: r["key"]):
            counts[tier, row["shape"]]["unique_eligible_blocks"] += 1
            shape_material[row["shape"]][row["material"]].append(row)
        strata = {shape: round_robin(material_rows) for shape, material_rows in shape_material.items()}
        for index, row in enumerate(round_robin(strata)):
            if index == CAP:
                break
            counts[tier, row["shape"]]["sampled"] += 1
            sample.append(row)
    if {(r["family"], r["tier"]) for r in sample} != set(unique) or len(unique) != 18:
        raise ValueError("The frozen panel must cover all family-by-tier strata")
    return sample, [{"tier": tier, "shape": shape, **counts[tier, shape]} for tier, shape in sorted(counts)], input_proofs


def choices(rank):
    flat = rank["luma_std"] < TEXTURED_THRESHOLD
    return {arm: rank["matches"]["open" if arm.startswith("open") else "closed"]
            ["pattern" if flat and arm.endswith("guard") else "pattern_then_chroma"]["top"] for arm in POLICIES}


def score_crop(rgb, points, indices, atlas):
    mask = np.zeros(len(UV_GRID), dtype=bool)
    mask[indices] = True
    x, y = np.asarray(points).T
    samples = rgb[y, x]
    return choices(atlas.ranks(samples, samples, mask))


def source_index(path, manifest_sha):
    report = read(path / "report/scores.json")
    if report["manifest_sha256"] != manifest_sha:
        raise ValueError("Archived hybrid cohort differs from V2 validation")
    receipt = read(path / "source/receipt.json", report["source_receipt_sha256"])
    if not receipt["complete"] or receipt["label_access"]:
        raise ValueError("Expected a complete source-only hybrid receipt")
    rows = {r["id"]: r for r in receipt["frames"]}
    charts = read(path / "charts/receipt.json", receipt["source_chart_sha256"])
    return (rows, {r["id"]: r for r in charts["frames"]},
            {r["id"]: r["arms"]["V1 hybrid, extra faces"]["registration"] for r in report["frames"]})


def source_pairs(path, name, faces, rgb, atlas, source):
    proof, charts, shifts = (item[name] for item in source)
    witnesses = read(path / "source/witnesses" / f"{name}.json", proof["evidence_sha256"])
    chart_path = path / "charts" / name / "charts.json"
    packet = read(chart_path, charts["charts_sha256"])
    support = read(chart_path.parent / "source-handoff/surfaces.json", packet["surfaces_sha256"])
    surfaces = {plane["id"]: plane["support"] for plane in support["planes"]}
    candidate = []
    for witness in witnesses:
        world = tuple(a + b for a, b in zip(witness["xyz"], shifts, strict=True))
        if witness["branch"] == "none" or world not in faces:
            continue
        evidence = witness["alternate_evidence"] if witness["branch"] == "alternate" else witness["evidence_xy"]
        face, row = faces[world]
        candidate.append((dict(evidence_xy=evidence), face, row, witness["branch"]))
    if not candidate:
        return []
    fields = path / "charts" / f"{name}.npz"
    read_checked(fields, charts["field_sha256"])
    with np.load(fields, allow_pickle=False) as field:
        normals = field["normal"]
    selected, cells = sample_chart_cells(packet, surfaces, rgb, [c[0] for c in candidate], normals)
    result = []
    for key, (_, face, row, branch) in zip(selected, candidate, strict=True):
        if key is None:
            raise ValueError(f"Saved {branch} witness no longer admits its source chart: {name}")
        points, mask, corners, _ = cells[key]
        used = points[mask]
        x, y = used.T
        same_face = face[y, x] == row["face_id"]
        result.append(dict(key=row["key"], branch=branch, same_face_samples=int(same_face.sum()),
                           source_samples=len(used), source_corners=corners.tolist(),
                           predictions=score_crop(rgb, used, np.flatnonzero(mask), atlas)))
    return result


def panel_image(path, rgb, row, scores):
    image = Image.fromarray((rgb * 255).astype(np.uint8))
    draw = ImageDraw.Draw(image)
    corners = [tuple(point) for point in row["corners"]]
    draw.line(corners + corners[:1], fill=(255, 211, 56), width=3)
    for x, y in row["points"]:
        draw.point((x, y), fill=(60, 240, 215))
    image.thumbnail((640, 400))
    patch = np.full((GRID * GRID, 3), 28, dtype=np.uint8)
    x, y = np.asarray(row["points"]).T
    patch[row["mask"]] = (rgb[y, x] * 255).astype(np.uint8)
    tile = Image.fromarray(patch.reshape(GRID, GRID, 3)).resize((144, 144), Image.Resampling.NEAREST)
    sheet = Image.new("RGB", (820, 460), "#182024")
    sheet.paste(image, (12, 50))
    sheet.paste(tile, (662, 50))
    draw = ImageDraw.Draw(sheet)
    draw.text((12, 10), row["id"], fill="white")
    draw.text((12, 28), f'{row["shape"]} | {row["material"]} | {len(row["mask"])} owned UV cells', fill="white")
    draw.text((662, 205), "Closed first", fill="white")
    draw.text((662, 220), scores["closed"][0].split(":")[-1], fill="white")
    draw.text((662, 245), "Broad first", fill="white")
    draw.text((662, 260), scores["open"][0].split(":")[-1], fill="white")
    draw.text((662, 283), "Gray = unscored UV", fill="white")
    sheet.save(path)


def totals(rows, closed_vocab, open_vocab):
    result = Counter(observations=len(rows))
    for row in rows:
        for name, vocabulary in (("closed", closed_vocab), ("open", open_vocab)):
            result[f"{name}_catalog"] += row["material"] in vocabulary
        for policy in POLICIES:
            rank = row["predictions"][policy]
            result[f"{policy}_top1"] += bool(rank) and rank[0] == row["material"]
            result[f"{policy}_top5"] += row["material"] in rank
    return dict(result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "hybrid", "out", "client"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    start = perf_counter()
    torch.set_num_threads(1)
    args.out.mkdir(parents=True, exist_ok=False)
    manifest = args.root / "validation.json"
    entries = read(manifest, FROZEN_VALIDATION)["frames"]
    if len(entries) != 108 or len({r["id"] for r in entries}) != 108:
        raise ValueError("Expected the complete admitted V2 validation manifest")
    if digest(args.client.read_bytes()) != ASSETS:
        raise ValueError("Expected the native producer's Java client")
    with ZipFile(args.client) as client:
        sample, eligibility, input_rows = inventory(args.root, entries,
                                                   ModelsWithUV(client, cutouts=True, realistic=True))
    freeze_time = perf_counter() - start
    frozen = args.out / "sample.json"
    write(frozen, dict(seed=SEED, max_per_family_tier=CAP, validation_sha256=FROZEN_VALIDATION,
                       client_sha256=ASSETS, minimum_distinct_owned_pixels=MIN_OWNED,
                       minimum_ownership=MIN_COVERAGE, eligibility=eligibility, frames=input_rows, rows=sample))
    sample_sha = digest(frozen.read_bytes())
    print(f"Frozen {len(sample)} eligible block faces in {freeze_time:.1f}s", flush=True)
    sample = read(frozen, sample_sha)["rows"]
    if digest(CHECKPOINT.read_bytes()) != SOURCE_CHECKPOINT:
        raise ValueError("Historical material vocabulary changed")
    vocabulary = set(torch.load(CHECKPOINT, map_location="cpu", weights_only=True)["materials"])
    atlas = PatternAtlas(ATLAS, vocabulary)
    broad = atlas.base.support["atlas_open"]
    source = source_index(args.hybrid, FROZEN_VALIDATION)
    groups = defaultdict(list)
    for row in sample:
        groups[row["id"]].append(row)
    examples = [min((r for r in sample if r["tier"] == tier), key=lambda r: r["key"])["key"] for tier in TIERS]
    paired, scores = [], []
    for name, batch in groups.items():
        folder = args.root / "frames" / name
        proof = input_rows[name]
        read_checked(folder / "rgb.png", proof["rgb.png"])
        with Image.open(folder / "rgb.png") as image:
            rgb = np.asarray(image.convert("RGB"), dtype=np.float32) / 255
        read_checked(folder / "labels.npz", proof["labels.npz"])
        with np.load(folder / "labels.npz", allow_pickle=False) as field:
            owners = field["face_id"]
        batch_faces = {}
        for row in batch:
            predictions = score_crop(rgb, row["points"], row["mask"], atlas)
            score = dict(row, predictions=predictions)
            scores.append(score)
            batch_faces[tuple(row["block_xyz"])] = (owners, score)
            if row["key"] in examples:
                panel_image(args.out / f"example-tier-{row['tier']}.png", rgb, row, predictions)
        paired.extend(source_pairs(args.hybrid, name, batch_faces, rgb, atlas, source))
    aggregate = {"all": totals(scores, vocabulary, broad)}
    for tier in TIERS:
        aggregate[TIERS[tier]] = totals([r for r in scores if r["tier"] == tier], vocabulary, broad)
    for shape in sorted({r["shape"] for r in scores}):
        aggregate[shape] = totals([r for r in scores if r["shape"] == shape], vocabulary, broad)
    for family in sorted({r["family"] for r in scores}):
        aggregate[family] = totals([r for r in scores if r["family"] == family], vocabulary, broad)
    by_key = {r["key"]: r for r in scores}
    pairs = []
    for name, subset in (
        ("chart_at_correct_coordinate", paired),
        ("chart_with_75_percent_same_face", [r for r in paired if r["same_face_samples"] >= .75 * r["source_samples"]]),
    ):
        oracle = [by_key[r["key"]] for r in subset]
        source_rows = [dict(by_key[r["key"]], predictions=r["predictions"]) for r in subset]
        pairs.append(dict(scope=name, oracle=totals(oracle, vocabulary, broad),
                          source=totals(source_rows, vocabulary, broad)))
    write(args.out / "scores.json", dict(sample_sha256=sample_sha, code_sha256=digest(Path(__file__).read_bytes()),
                                         atlas=atlas.base.receipt, source_checkpoint_sha256=SOURCE_CHECKPOINT,
                                         hybrid_source_receipt_sha256=digest((args.hybrid / "source/receipt.json").read_bytes()),
                                         device="cpu", freeze_seconds=freeze_time, wall_seconds=perf_counter()-start,
                                         eligibility=eligibility, totals=aggregate, pairs=pairs, rows=scores,
                                         source_pairs=paired, example_keys=examples))
    print(json.dumps(dict(aggregate=aggregate, pairs=pairs), indent=2), flush=True)


if __name__ == "__main__":
    main()
