"""Score fixed learned and atlas material shortlists on paired reference and RGB supports."""

import argparse
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
from PIL import Image
import torch

from evaluation.calibrated_depth_pilot import BASELINE_SHA256, CAMERA_SHA256, check_hash, invert, substitute_depth
from evaluation.calibrated_depth_support import geometry_fingerprint, read_development_depth
from evaluation.camera_relative_pilot import ATLAS_RECEIPT, DEVELOPMENT_SHA256, TRAIN_SHA256, cohort
from evaluation.depth_prior_pilot import fixed_score, read, secondary_depth, secondary_receipts
from evaluation.image_depth_calibration import HISTORICAL_SHA256, load_frozen
from evaluation.material_atlas_probe import GRID, MIN_GRID_SAMPLES, TOP_K, load_atlas, pixel_groups, quad_samples
from evaluation.material_atlas_swap import CROP_MASK, CROP_SIZE, NATIVE_PATCH_SIZE
from evaluation.material_swap import fingerprint
from evaluation.pretrained_depth_global_shift import GLOBAL
from evaluation.secondary_depth_check import SECONDARY_SHA256
from evaluation.training_report import trace
from training.dataset import digest, frame
from unrenderer.camera_relative import build_from_centers, predict_maps
from unrenderer.native import native_rgb


LEARNED = "learned"
CLOSED = "atlas_closed"
OPEN = "atlas_open"
UNION_CLOSED = "fusion_closed"
UNION_OPEN = "fusion_open"
ATLAS_ARMS = (CLOSED, OPEN)
ARMS = (LEARNED, CLOSED, UNION_CLOSED, OPEN, UNION_OPEN)
FUSIONS = {UNION_CLOSED: CLOSED, UNION_OPEN: OPEN}
RANK_CONSTANT = 3
LEGACY = "winner_and_legacy_crop"
FULL_CROP = "matched_full_crop"
VOXEL_MASK = "matched_same_voxel_mask"
SOURCE_CONTEXTS = (LEGACY, FULL_CROP, VOXEL_MASK)


def rr(rank):
    return 1 / (RANK_CONSTANT + rank + 1)


def ranked(values):
    return sorted(values, key=lambda name: (-values[name], name))[:TOP_K]


def rank_fusion(learned, atlas):
    left = {name: i for i, name in enumerate(learned)}
    right = {name: i for i, name in enumerate(atlas)}
    missing = TOP_K
    def key(name):
        a, b = left.get(name, missing), right.get(name, missing)
        score = (rr(a) if a < missing else 0) + (rr(b) if b < missing else 0)
        return -score, min(a, b), a, name
    return sorted(left.keys() | right.keys(), key=key)[:TOP_K]


def learned_values(probabilities, y, x):
    width = probabilities.shape[1]
    indices, weights = np.unique((y // NATIVE_PATCH_SIZE) * width + x // NATIVE_PATCH_SIZE, return_counts=True)
    return np.average(probabilities.reshape(-1, probabilities.shape[-1])[indices], axis=0, weights=weights)


def prediction(values, materials, atlas_rankings, atlas_scores, *, pooled=False):
    model = sorted(range(len(materials)), key=lambda index: (-values[index], materials[index]))[:TOP_K]
    learned = [materials[index] for index in model]
    material_ranks = {LEARNED: learned, **atlas_rankings, **{
        arm: rank_fusion(learned, atlas_rankings[atlas]) for arm, atlas in FUSIONS.items()}}
    closed = atlas_rankings[CLOSED]
    atlas_gap = None if pooled or len(closed) < 2 else atlas_scores[CLOSED][closed[1]] - atlas_scores[CLOSED][closed[0]]
    return dict(rank=material_ranks, confidence=float(values[model[0]]), atlas_closed_gap=atlas_gap,
                retrieved={arm: set(options) for arm, options in atlas_scores.items()})


def confidence_bin(value):
    return ("0-.25", ".25-.50", ".50-.75", ".75-1")[min(int(value * 4), 3)]


def classify(counter, record, truth, coverage):
    rankings = record["rank"]
    counter["examples"] += 1
    counter["learned_atlas_agree_top1"] += rankings[LEARNED][:1] == rankings[CLOSED][:1]
    for arm in ARMS:
        options = rankings[arm]
        counter[arm + "_catalog"] += truth in coverage[arm]
        counter[arm + "_top1"] += options[:1] == [truth]
        counter[arm + "_top5"] += truth in options
        counter[arm + "_list_entries"] += len(options)
    for arm in ATLAS_ARMS:
        learned, atlas = rankings[LEARNED], rankings[arm]
        union = set(learned) | set(atlas)
        counter[arm + "_retrieved"] += truth in record["retrieved"][arm]
        counter[arm + "_union_raw_entries"] += len(union)
        counter[arm + "_union_raw_oracle"] += truth in union
        counter[arm + "_top1_oracle"] += truth in learned[:1] or truth in atlas[:1]
        counter[arm + "_top5_gained_vs_learned"] += truth in atlas and truth not in learned
        counter[arm + "_top1_gained_vs_learned"] += atlas[:1] == [truth] and learned[:1] != [truth]
        counter[arm + "_top1_lost_vs_learned"] += atlas[:1] != [truth] and learned[:1] == [truth]
    for arm in FUSIONS:
        counter[arm + "_top1_gained_vs_learned"] += rankings[arm][:1] == [truth] and rankings[LEARNED][:1] != [truth]
        counter[arm + "_top1_lost_vs_learned"] += rankings[arm][:1] != [truth] and rankings[LEARNED][:1] == [truth]


def populations(block, confidence, coverage, rare):
    name = block["block_id"]
    strata = ["all", "geometry/" + ("full_cube" if block["geometry_kind"] == "full_cube" else "decorative"),
              f"id/{name}", "confidence/" + confidence_bin(confidence),
              "catalog/learned" if name in coverage[LEARNED] else "catalog/learned_oov"]
    if name.endswith(("terracotta", "concrete")):
        strata.append("material/smooth_proxy")
    if name.endswith(("planks", "bricks", "tiles")):
        strata.append("material/textured_proxy")
    if name in rare:
        strata.append("material/rare_train_quartile")
    return strata


def tally(counts, block, record, coverage, rare, slices=()):
    names = populations(block, record["confidence"], coverage, rare)
    if record["atlas_closed_gap"] is not None:
        names.append("atlas_closed/top_error_tie" if abs(record["atlas_closed_gap"]) <= 1e-9
                     else "atlas_closed/top_error_strict")
    for name in (*names, *slices):
        classify(counts[name], record, block["block_id"], coverage)


def reference_recognition(rgb, probabilities, materials, atlas, coverage, rare, owners, visible, faces):
    face_counts, owner_counts = defaultdict(Counter), defaultdict(Counter)
    by_owner = defaultdict(list)
    for face_id, y, x in pixel_groups(owners):
        face = faces[face_id]
        if face["visible_pixels"] != len(y):
            raise ValueError("Reference pixels differ from the native first-hit receipt")
        values = learned_values(probabilities, y, x)
        grid, kept = quad_samples(rgb, owners, face_id, np.asarray(face["corners_px"]))
        atlas_ranks, scores = atlas.rank_with_scores(rgb[y, x], grid, kept)
        block = visible[face_id]
        result = prediction(values, materials, atlas_ranks, scores)
        tally(face_counts, block, result, coverage, rare, (
            "atlas_rectification/grid" if len(grid) >= MIN_GRID_SAMPLES else "atlas_rectification/descriptor_only",
            "face_area/1-63" if len(y) < 64 else "face_area/64+",
        ))
        by_owner[block["id"]].append((block, values, atlas_ranks, result["retrieved"]))
    for records in by_owner.values():
        values = np.mean([rec[1] for rec in records], axis=0)
        atlas_ranks, retrieved = {}, {}
        for arm in ATLAS_ARMS:
            rank_scores = Counter()
            for rec in records:
                rank_scores.update({material: rr(i) for i, material in enumerate(rec[2][arm])})
            atlas_ranks[arm] = ranked(rank_scores)
            retrieved[arm] = set.union(*(rec[3][arm] for rec in records))
        result = prediction(values, materials, atlas_ranks, retrieved, pooled=True)
        tally(owner_counts, records[0][0], result, coverage, rare,
              ("owner/single_face" if len(records) == 1 else "owner/multiple_faces",))
    return face_counts, owner_counts


def voxel_index(centers, valid, confidence, build):
    points = centers[valid]
    relative = np.rint(points - points[confidence[valid].argmax()]).astype(np.int64)
    lookup = {tuple(block["xyz"]): i for i, block in enumerate(build["blocks"])}
    result = np.full(valid.shape, -1, dtype=np.int32)
    result[valid] = [lookup[tuple(p)] for p in relative.tolist()]
    return result


def float_box(values):
    return np.asarray(Image.fromarray(values).resize((GRID, GRID), Image.Resampling.BOX)).ravel()


def source_ranks(image, rgb, probabilities, materials, atlas, patch_index, build):
    records = []
    width, height = image.size
    for index, block in enumerate(build["blocks"]):
        px, py = block["evidence_xy"]
        x, y = (p * NATIVE_PATCH_SIZE + NATIVE_PATCH_SIZE // 2 for p in (px, py))
        radius = CROP_SIZE // 2
        x0, y0, x1, y1 = max(x - radius, 0), max(y - radius, 0), min(x + radius, width), min(y + radius, height)
        yy, xx = np.mgrid[y0:y1, x0:x1]
        pixels = rgb[y0:y1, x0:x1]
        source = image.crop((x0, y0, x1, y1))
        grid = np.asarray(source.resize((GRID, GRID), Image.Resampling.BOX), dtype=np.float32).reshape(-1, 3) / 255
        full_ranks, full_scores = atlas.rank_with_scores(pixels.reshape(-1, 3), grid, CROP_MASK)
        full_values = learned_values(probabilities, yy.ravel(), xx.ravel())
        legacy = prediction(probabilities[py, px], materials, full_ranks, full_scores)
        if legacy["rank"][LEARNED][0] != block["block_id"]:
            raise ValueError("Winner's learned material differs from frozen geometry material")
        full = prediction(full_values, materials, full_ranks, full_scores)
        mask = patch_index[yy // NATIVE_PATCH_SIZE, xx // NATIVE_PATCH_SIZE] == index
        if not mask.any():
            raise ValueError("A winning voxel lost its source patch")
        if mask.all():
            pooled = full
        else:
            coverage = float_box(mask.astype(np.float32))
            kept = coverage >= .5
            numerator = np.column_stack([float_box(pixels[..., channel] * mask) for channel in range(3)])
            masked_grid = numerator[kept] / coverage[kept, None]
            mask_ranks, mask_scores = atlas.rank_with_scores(pixels[mask], masked_grid, kept)
            values = learned_values(probabilities, yy[mask], xx[mask])
            pooled = prediction(values, materials, mask_ranks, mask_scores)
        records.append({LEGACY: legacy, FULL_CROP: full, VOXEL_MASK: pooled, "support_pixels": int(mask.sum())})
    return records


def archived_counts(row, observed):
    return all(row[key] == observed[key] for key in ("correct", "missing", "extras", "correct_id", "own", "own_id"))


def grade_placements(entry, build, candidates, owners, visible, original, old_atlas, coverage, rare):
    registration = original["registration"]
    truth = {tuple(block["xyz_world"]): block for block in visible.values()}
    baseline = fixed_score(entry, build, owners, visible, {point: block["block_id"] for point, block in truth.items()}, registration)
    if baseline != original:
        raise ValueError(f"Frozen learned build no longer matches at its registered coordinates: {entry['id']}")
    traced = trace(build, owners, visible, registration)
    scores = {context: dict(coordinate=Counter(), photographed=defaultdict(Counter)) for context in SOURCE_CONTEXTS}
    for (point, (own, _)), choices in zip(traced.items(), candidates, strict=True):
        block = truth.get(point)
        if block is None:
            continue
        for context, row in scores.items():
            record = choices[context]
            classify(row["coordinate"], record, block["block_id"], coverage)
            if own:
                tally(row["photographed"], block, record, coverage, rare, (
                    "predicted_support/at_least_half_crop" if choices["support_pixels"] >= CROP_SIZE ** 2 // 2
                    else "predicted_support/below_half_crop",))
    legacy = scores[LEGACY]
    for arm, archived in ((LEARNED, original), (CLOSED, old_atlas)):
        metrics = dict(baseline, correct_id=legacy["coordinate"][arm + "_top1"],
                       own_id=legacy["photographed"]["all"][arm + "_top1"])
        if not archived_counts(archived, metrics):
            raise ValueError(f"Frozen winner crop disagrees with historical {arm} on {entry['id']}")
    return {"correct": baseline["correct"], "missing": baseline["missing"], "extras": baseline["extras"],
            "own": baseline["own"], "registration": registration, "contexts": scores}


def rare_ids(root, entries, materials):
    counts = Counter()
    for entry in entries:
        _, _, visible = frame(root, entry, "train")
        counts.update(block["block_id"] for block in {block["id"]: block for block in visible.values()}.values())
    if set(counts) != set(materials):
        raise ValueError("Training reference counts and learned vocabulary differ")
    rare = sorted(counts, key=lambda name: (counts[name], name))[:len(materials) // 4]
    return rare, dict(counts)


def reduce_frames(frames):
    result = defaultdict(lambda: defaultdict(Counter))
    placement = Counter()
    for row in frames:
        for context in ("reference_face", "reference_owner"):
            for name, counts in row[context].items():
                result[context][name].update(counts)
        scored = row["placements"]
        placement.update({key: scored[key] for key in ("correct", "missing", "extras", "own")})
        for context, section in scored["contexts"].items():
            result[context]["coordinate"].update(section["coordinate"])
            for name, counts in section["photographed"].items():
                result[context][name].update(counts)
    denominator = placement["correct"] * 2 + placement["missing"] + placement["extras"]
    return dict(placement=placement, contexts=result, typed_f1={context: {
        arm: 2 * result[context]["coordinate"][arm + "_top1"] / denominator if denominator else 1.
        for arm in ARMS} for context in SOURCE_CONTEXTS})


def save_source(stream, role, entry, build, records):
    row = dict(cohort=role, frame_id=entry["id"], frame_sha256=entry["frame_sha256"],
               winners=[dict(evidence_xy=block["evidence_xy"], relative_xyz=block["xyz"],
                             support_pixels=record["support_pixels"], ranks={key: record[key]["rank"] for key in SOURCE_CONTEXTS})
                        for block, record in zip(build["blocks"], records, strict=True)])
    stream.write(json.dumps(row, separators=(",", ":")) + "\n")


@torch.inference_mode()
def run(args):
    start = perf_counter()
    torch.set_num_threads(1)
    hashes = {role: check_hash(getattr(args, role), expected) for role, expected in (
        ("train", TRAIN_SHA256), ("primary", DEVELOPMENT_SHA256), ("secondary", SECONDARY_SHA256),
        ("median_archive", HISTORICAL_SHA256))}
    entries = {role: cohort(getattr(args, role)) for role in ("train", "primary", "secondary")}
    if [len(v) for v in entries.values()] != [48, 16, 16] or len({row["family"] for rows in entries.values() for row in rows}) != 40:
        raise ValueError("Use the frozen family-disjoint 48/16/16 cohorts")
    model, camera, saved, rays, calibration, primary_control, primary_fields = load_frozen(args.camera_run)
    materials = saved["materials"]
    atlas = load_atlas(args.atlas, set(materials))
    if atlas.receipt != ATLAS_RECEIPT:
        raise ValueError("Expected the exact previously scored Java 26.3 atlas")
    coverage = {LEARNED: set(materials), **atlas.support, **{key: set(materials) | atlas.support[arm] for key, arm in FUSIONS.items()}}
    rare, training_counts = rare_ids(args.root, entries["train"], materials)
    sec_cache = args.camera_run / "source-depth-secondary"
    secondary_control, secondary_fields = secondary_receipts(sec_cache, args.camera_run / "secondary-depth.json", entries["secondary"])
    build_archive = read(args.median_archive)["folds"]
    olds = {
        "primary": read(args.primary_atlas)["arms"][GLOBAL]["scores"]["fitted_translation"][CLOSED]["frames"],
        "secondary": read(args.secondary_atlas)["atlas_global"]["frames"],
    }
    reports = {}
    with gzip.open(args.out / "source-winners.jsonl.gz", "wt", encoding="utf-8", newline="\n") as stream:
        for role, split, cache, fields, depth_reader, control in (
            ("primary", "train", args.camera_run / "v1-full", primary_fields, read_development_depth, primary_control),
            ("secondary", "validation", sec_cache, secondary_fields, secondary_depth, secondary_control),
        ):
            if args.fold not in ("both", role):
                continue
            frozen = {row["id"]: row["build_sha256"][GLOBAL] for row in build_archive[role]["frames"]}
            archived_atlas = {row["id"]: row for row in olds[role]}
            fold_rows = []
            for entry in entries[role][:1] if args.smoke else entries[role]:
                start_image = perf_counter()
                name = entry["id"]
                rgb_path = args.root / "frames" / name / "rgb.png"
                raw = depth_reader(cache, entry, rgb_path, fields[name])
                tensor = native_rgb(rgb_path)
                probabilities = model(tensor[None])[0][0].softmax(0)
                confidence, ids = (value.numpy() for value in probabilities.max(0))
                probabilities = probabilities[1:].permute(1, 2, 0).numpy()
                camera_maps = predict_maps(rgb_path, camera, saved)
                votes = camera_maps["votes"]
                base = votes[..., 2].astype(np.float64)
                valid = (ids > 0) & np.isfinite(confidence) & np.isfinite(votes).all(-1) & (base > 0)
                ray = rays + votes[..., :2] / np.where(valid, base, 1)[..., None]
                depth = substitute_depth(raw, base, valid, calibration)[0][GLOBAL]
                centers = invert(ray, depth, camera_maps["rotation"])
                build = build_from_centers(centers, ids, confidence, materials)
                if fingerprint(build) != frozen[name]:
                    raise ValueError(f"Frozen V1 affine build did not replay: {name}")
                patch_index = voxel_index(centers, valid, confidence, build)
                with Image.open(rgb_path) as source:
                    image = source.convert("RGB")
                rgb = np.asarray(image, dtype=np.float32) / 255
                source_choices = source_ranks(image, rgb, probabilities, materials, atlas, patch_index, build)
                save_source(stream, role, entry, build, source_choices)
                stream.flush()

                # Complete RGB-only choices before opening the screenshot's reference owners and materials.
                _, owners, visible = frame(args.root, entry, split)
                client = read(rgb_path.parent / "frame.json")["client_sha256"]
                if client != atlas.receipt["client_sha256"]:
                    raise ValueError("Capture and atlas must use the same client")
                labels = read(rgb_path.parent / "labels.json")
                faces, owner_groups = reference_recognition(rgb, probabilities, materials, atlas, coverage, rare, owners,
                                                            visible, {face["id"]: face for face in labels["faces"]})
                placed = grade_placements(entry, build, source_choices, owners, visible,
                                          control[GLOBAL][name], archived_atlas[name], coverage, rare)
                fold_rows.append(dict(**entry, rgb_sha256=digest(rgb_path), depth_sha256=fields[name]["depth_sha256"],
                                      build_sha256=frozen[name], geometry_and_winners_sha256=geometry_fingerprint(build),
                                      reference_face=faces, reference_owner=owner_groups, placements=placed))
                print(f"{role} {name}: {faces['all']['examples']} reference faces, "
                      f"{len(build['blocks'])} frozen winners in {perf_counter() - start_image:.2f}s", flush=True)
            reports[role] = dict(families={family: reduce_frames([row for row in fold_rows if row["family"] == family])
                                           for family in sorted({row["family"] for row in fold_rows})},
                                 frames=fold_rows, summary=reduce_frames(fold_rows))
    return dict(scope="Paired reference native faces, true-owner face groups and source-only frozen affine winners.",
                catalog_sizes={key: len(options) for key, options in coverage.items()},
                rare_train_quartile=rare, train_material_owner_counts=training_counts,
                rank_fusion="Equal reciprocal ranks from both top-five lists, truncated to five. Break ties "
                            "by best individual rank, learned rank, then ID. Unrestricted union is oracle coverage only.",
                reference_support="Original first-hit face pixels and masked projected grids; rank owner material "
                                  "by equal weight per visible face. Atlas aggregates only retained face ranks.",
                predicted_support="One fixed winner per original affine voxel. Compare legacy winner versus crop, "
                                  "matched 16px full crop, and same-voxel native patches inside that crop. Atlas "
                                  "masked grids retain bins with at least half support. No geometry or registration change.",
                confidence="Unconditional learned top-one softmax, quarter-width bins. Atlas top-error ties "
                           "use uncalibrated error gap <=1e-9; this slice is unavailable for owner face pooling.",
                atlas=atlas.receipt, artifacts_sha256={**hashes, "baseline": BASELINE_SHA256, "camera": CAMERA_SHA256,
                    "primary_atlas": digest(args.primary_atlas), "secondary_atlas": digest(args.secondary_atlas),
                    "matcher": digest(Path(load_atlas.__code__.co_filename)), "evaluator": digest(Path(__file__)),
                    "source_winners": digest(args.out / "source-winners.jsonl.gz")},
                folds=reports, elapsed_seconds=perf_counter() - start)


def self_test():
    learned = ["a", "b", "c", "d", "e"]
    atlas = ["x", "b", "f", "g", "h"]
    assert rank_fusion(learned, atlas) == ["b", "a", "x", "c", "f"]
    assert len(rank_fusion(learned, atlas)) == 5 and len(set(learned + atlas)) == 9
    patch_values = np.array([[[.3, .1], [.1, .4]]])
    np.testing.assert_allclose(learned_values(patch_values, np.array([0, 1, 2]), np.array([1, 5, 6])), [.5/3, .3])
    assert confidence_bin(0.) == "0-.25" and confidence_bin(1.) == ".75-1"


def main():
    if sys.argv[1:] == ["--self-test"]:
        self_test()
        print("Rank fusion, equal budget, pixel-weighted learned support and confidence bins passed")
        return
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "camera-run", "atlas", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    for path, name in (("train", "datasets/camera-relative/train.json"), ("primary", "datasets/camera-relative/development.json"),
                       ("secondary", "datasets/camera-relative/secondary.json"),
                       ("primary-atlas", "experiments/camera-relative/calibrated-depth-support.json"),
                       ("secondary-atlas", "experiments/camera-relative/secondary-depth-atlas.json"),
                       ("median-archive", "experiments/pretrained-depth-prior/depth-global-shift.json")):
        parser.add_argument("--" + path, type=Path, default=Path(name))
    parser.add_argument("--fold", choices=("both", "primary", "secondary"), default="both")
    parser.add_argument("--smoke", action="store_true", help="Score one frame of each selected fold.")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    report = run(args)
    with (args.out / "scores.json").open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(report, stream, separators=(",", ":"), allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
