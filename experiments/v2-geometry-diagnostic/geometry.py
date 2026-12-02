"""Apply recorded geometry interventions to the frozen V2 hybrid decoder."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import numpy as np
import torch


PILOT = Path(__file__).resolve().parents[1] / "realistic-v2-pilot"
sys.path.insert(0, str(PILOT))
import hybrid_source as archive
from evaluate import TIERS, catalog, choose, cohort, pooled, reference_shape, registration
from hybrid_grade import COUNTS, grade, verified
from neighbor_filter import (build_from_centers, choose_wide_rotation, estimate_metric_scale,
                             filtered_builds, invert, metric_multiplier, patch_rays, predicted_fields,
                             substitute_depth)
from training.dataset import digest, frame


SOURCE = "source"
POSE = "recorded-camera"
SURFACE = "first-hit-depth"
POSE_SURFACE = "recorded-camera-and-first-hit-depth"
CENTER = "owner-center-depth"
POSE_CENTER = "recorded-camera-and-owner-center-depth"
MATCHED = "recorded-camera-and-owner-center"
VISIBLE = "recorded-owner-center-and-foreground"
ARMS = (SOURCE, POSE, SURFACE, POSE_SURFACE, CENTER, POSE_CENTER, MATCHED, VISIBLE)
TEXTURE_ARMS = (SOURCE, POSE_SURFACE, MATCHED, VISIBLE)
ARM_DESCRIPTIONS = {
    SOURCE: "Historical RGB pose, calibrated multiplier depth, and learned center ray.",
    POSE: "Recorded world-to-camera rotation with source center ray, metric depth and foreground.",
    SURFACE: "Recorded first-hit surface z substituted for center z on overlapping patches, with source rotation and center ray.",
    POSE_SURFACE: "Recorded rotation plus first-hit surface z substituted for center z on overlapping patches.",
    CENTER: "Recorded owner block center z on overlapping eligible patches, with source rotation and center ray.",
    POSE_CENTER: "Recorded rotation plus recorded owner center z, preserving the source center ray.",
    MATCHED: "Recorded rotation, owner center ray and owner center z on source/visible eligible overlap; source-only patches survive.",
    VISIBLE: "Exact owner center geometry and visible-only patch foreground, including previously missed foreground; frozen non-background material logits select its IDs.",
}


def identity(build):
    return {(tuple(row["xyz"]), row["block_id"], tuple(row["evidence_xy"])) for row in build["blocks"]}


def positions_and_witnesses(build):
    return {(tuple(row["xyz"]), tuple(row["evidence_xy"])) for row in build["blocks"]}


def frozen_source(rgb, cache, cached, state):
    model, reader, weights, rays, calibration = state
    archive.check(rgb, cached["rgb_sha256"])
    field = cache / f"{cached['id']}.npz"
    archive.check(field, cached["field_sha256"])
    with np.load(field, allow_pickle=False) as data:
        normals = data["normal"]
        inverse = data["depth"].astype(np.float64)
    packet_path = cache / cached["id"] / "charts.json"
    packet = verified(packet_path, cached["charts_sha256"])
    ids, confidence, _, learned, valid, ray, rotation = predicted_fields(rgb, model, reader, weights, rays)
    affine = substitute_depth(inverse, learned, valid, calibration)[0]["v1_global_affine"]
    slope, intercept = calibration["global_affine"]
    wide, _ = choose_wide_rotation(rotation, normals, valid)
    ruler = estimate_metric_scale(packet, inverse.astype(np.float32), np.asarray(weights["intrinsic"]),
                                 slope, intercept, valid=valid)
    depth, _ = metric_multiplier(affine, valid, slope, intercept, calibration["clip_depth_blocks"], ruler)
    alt_confidence, alt_ids = model.logits.softmax(0)[1:].max(0)
    return dict(ray=ray, depth=depth, valid=valid, ids=ids, confidence=confidence, rotation=wide,
                normals=normals, rays=rays, material_ids=alt_ids.numpy()+1,
                material_confidence=alt_confidence.numpy())


def recorded(rgb, owners, visible, checkpoint):
    labels = archive.read(rgb.parent / "labels.json")
    camera = labels["camera"]
    k = np.asarray(camera["K"])
    rotation = np.asarray(camera["world_to_camera_rotation"])
    eye = np.asarray(camera["eye_world"])
    if (camera["image_size"] != [1440, 900] or camera["pixel_center_offset"] != [0.5, 0.5]
            or camera["camera_axes"] != ["right", "down", "forward"]
            or camera["depth_unit"] != "blocks along camera forward"
            or not np.allclose(k, checkpoint["intrinsic"], atol=1e-3, rtol=0)
            or not np.allclose(rotation @ rotation.T, np.eye(3), atol=1e-7, rtol=0)
            or not np.isclose(np.linalg.det(rotation), 1, atol=1e-7, rtol=0)):
        raise ValueError(f"Unsupported recorded camera convention: {rgb}")
    p = k @ np.column_stack((rotation, -rotation @ eye))
    if not np.allclose(p, camera["world_to_pixel_homogeneous"], atol=1e-6, rtol=0):
        raise ValueError(f"Camera matrix disagrees with K, R and eye: {rgb}")
    sampled = owners[2::4, 2::4]
    with np.load(rgb.parent / "labels.npz", allow_pickle=False) as raster:
        depth = raster["depth_z"][2::4, 2::4].astype(np.float64)
    hit = sampled > 0
    if not np.array_equal(np.isfinite(depth) & (depth > 0), hit):
        raise ValueError(f"Depth support and first-hit foreground differ: {rgb}")
    rays = patch_rays(checkpoint["size"], k)
    lookup_center = np.full((int(owners.max())+1, 3), np.nan)
    lookup_owners = np.zeros(len(lookup_center), dtype=int)
    lookup_plane_corner = np.zeros_like(lookup_center)
    lookup_plane_normal = np.zeros_like(lookup_center)
    reprojection_error = 0.
    for face in labels["faces"]:
        face_id = face["id"]
        block = visible[face_id]
        lookup_center[face_id] = np.asarray(block["xyz_world"])+0.5
        lookup_owners[face_id] = block["id"]
        corners = np.asarray(face["corners_world"])
        normal = np.cross(corners[1]-corners[0], corners[2]-corners[0])
        lookup_plane_corner[face_id] = corners[0]
        lookup_plane_normal[face_id] = normal / np.linalg.norm(normal)
        pixels = np.asarray(face["corners_px"])
        homogeneous = (corners-eye) @ (k @ rotation).T
        checked = (homogeneous[:, 2] > 0) & ~np.all(pixels == -1, axis=1)
        if checked.any():
            projected = homogeneous[checked, :2] / homogeneous[checked, 2:]
            reprojection_error = max(reprojection_error, float(np.abs(projected-pixels[checked]).max()))
    surface_camera = np.column_stack((rays[hit]*depth[hit, None], depth[hit]))
    surface_world = surface_camera @ rotation + eye
    residual = (surface_world - lookup_plane_corner[sampled[hit]])*lookup_plane_normal[sampled[hit]]
    plane_error = float(np.abs(residual.sum(axis=-1)).max())
    if reprojection_error > .001 or plane_error > .002:
        raise ValueError(f"Projection round trip failed on {rgb}: {reprojection_error}px, {plane_error} blocks")
    centers_world = lookup_center[sampled]
    centers_camera = (centers_world-eye) @ rotation.T
    positive = hit & (centers_camera[..., 2] > 0)
    center_z = centers_camera[..., 2]
    center_ray = centers_camera[..., :2] / np.where(positive, center_z, 1)[..., None]
    roundtrip = invert(center_ray, center_z, rotation)+eye
    center_error = float(np.abs(roundtrip[positive]-centers_world[positive]).max())
    if center_error > 1e-6:
        raise ValueError(f"Recorded center inversion failed: {rgb}")
    diagnostics = dict(max_corner_pixel_error=reprojection_error, max_surface_plane_error_blocks=plane_error,
                       max_owner_center_error_blocks=center_error, sampled_first_hit_patches=int(hit.sum()),
                       first_hits_with_nonpositive_owner_center=int((hit & ~positive).sum()))
    return dict(rotation=rotation, eye=eye, surface_z=depth, center_z=center_z, center_ray=center_ray,
                hit=hit, eligible=positive, sampled_owner=lookup_owners[sampled],
                diagnostics=diagnostics)


def specs(source, reference):
    ray, depth, valid, rotation = (source[key] for key in ("ray", "depth", "valid", "rotation"))
    ref_rotation = reference["rotation"]
    hit = valid & reference["hit"]
    eligible = valid & reference["eligible"]
    surface_depth = np.where(hit, reference["surface_z"], depth)
    center_depth = np.where(eligible, reference["center_z"], depth)
    center_ray = np.where(eligible[..., None], reference["center_ray"], ray)
    return {
        SOURCE: (ray, depth, valid, rotation),
        POSE: (ray, depth, valid, ref_rotation),
        SURFACE: (ray, surface_depth, valid, rotation),
        POSE_SURFACE: (ray, surface_depth, valid, ref_rotation),
        CENTER: (ray, center_depth, valid, rotation),
        POSE_CENTER: (ray, center_depth, valid, ref_rotation),
        MATCHED: (center_ray, center_depth, valid, ref_rotation),
        VISIBLE: (reference["center_ray"], reference["center_z"], reference["eligible"], ref_rotation),
    }


def assemble(rgb, arm, spec, source, archive_state):
    ray, depth, valid, rotation = spec
    centers = invert(ray, depth, rotation)
    centers[~valid] = np.nan
    ids_key, confidence_key = ("material_ids", "material_confidence") if arm == VISIBLE else ("ids", "confidence")
    ids, confidence = source[ids_key], source[confidence_key]
    fields = (centers, confidence, valid, source["normals"], rotation, source["rays"])
    parent = build_from_centers(centers, ids, confidence, archive_state[2]["materials"])
    outputs, budget, _, _ = filtered_builds(parent, *fields, rgb)
    anchor_index = int(confidence[valid].argmax())
    return parent, outputs["adjacency"][0], fields, budget, centers[valid][anchor_index]


def reach(source, ref, visible):
    owner = ref["sampled_owner"]
    maps = {block["id"]: block for block in visible.values()}
    groups = {
        "label_owners": set(maps),
        "sampled_owners": set(owner[ref["hit"]].tolist()),
        "source_foreground_owners": set(owner[ref["hit"] & source["valid"]].tolist()),
        "positive_center_owners": set(owner[ref["eligible"]].tolist()),
        "source_positive_center_owners": set(owner[ref["eligible"] & source["valid"]].tolist()),
    }
    result = {key: len(values) for key, values in groups.items()}
    result["shape_counts"] = {key: Counter(reference_shape(maps[block]) for block in values)
                              for key, values in groups.items()}
    result["source_patch_count"] = int(source["valid"].sum())
    result["source_and_labeled_patch_count"] = int((source["valid"] & ref["hit"]).sum())
    return result


def evaluate_build(build, owners, visible, truth, shift, words, categories):
    row, _, _, traced = grade(build, owners, visible, truth, shift, words, words, categories)
    return dict(row, inference_seconds=0.), traced


def evaluate_frame(args, entry, source_row, score_row, cached, cache, state, atlas, categories):
    rgb, owners, visible = frame(args.root, entry, "validation")
    source = frozen_source(rgb, cache, cached, state)
    reference = recorded(rgb, owners, visible, state[2])
    truth = {tuple(block["xyz_world"]): block for block in visible.values()}
    words = set(state[2]["materials"])
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.cache / "source"
    name = entry["id"]
    saved_parent = verified(path / "multiplier-parent" / f"{name}.json", source_row["builds"]["multiplier-parent"])
    saved_texture = verified(path / "extra-faces" / f"{name}.json", source_row["builds"]["extra-faces"])
    baseline = score_row["arms"]["V1 hybrid, extra faces"]
    results = dict(entry, projection=reference["diagnostics"], reach=reach(source, reference, visible),
                   arms={}, parents={}, texture={}, known_origin={}, builds={})
    for arm, geometry in specs(source, reference).items():
        parent, filtered, fields, budget, anchor = assemble(rgb, arm, geometry, source, state)
        shift = registration({tuple(block["xyz"]) for block in parent["blocks"]}, truth)
        first, _ = evaluate_build(parent, owners, visible, truth, shift, words, categories)
        after, _ = evaluate_build(filtered, owners, visible, truth, shift, words, categories)
        if arm == SOURCE:
            parent_identity, saved_identity = identity(parent), identity(saved_parent)
            filtered_witnesses = positions_and_witnesses(filtered)
            archived_witnesses = positions_and_witnesses(saved_texture)
            if parent_identity != saved_identity or filtered_witnesses != archived_witnesses:
                archive.write(args.out / "source-parity-failure.json", dict(
                    id=name, device=args.device, archived_build_hashes=source_row["builds"],
                    parent_replay_only=sorted(parent_identity-saved_identity),
                    parent_archive_only=sorted(saved_identity-parent_identity),
                    filtered_replay_only=sorted(filtered_witnesses-archived_witnesses),
                    filtered_archive_only=sorted(archived_witnesses-filtered_witnesses)))
                raise ValueError(f"Source geometry/witness parity failed: {name}")
            prior = score_row["arms"]["V1 hybrid multiplier, before filtering"]
            if any(first[key] != prior[key] for key in COUNTS) or shift != tuple(prior["registration"]):
                raise ValueError(f"Source parent metric parity failed: {name}")
            exact, _ = evaluate_build(saved_texture, owners, visible, truth, shift, words, categories)
            if any(exact[key] != baseline[key] for key in COUNTS) or shift != tuple(baseline["registration"]):
                raise ValueError(f"Saved source extra-faces score parity failed: {name}")
        results["arms"][arm] = after
        results["parents"][arm] = first
        if arm in (MATCHED, VISIBLE):
            known_shift = tuple(np.rint(reference["eye"]+anchor-.5).astype(int).tolist())
            results["known_origin"][arm], _ = evaluate_build(
                filtered, owners, visible, truth, known_shift, words, categories)
            if arm == VISIBLE and (first["own"] != results["reach"]["positive_center_owners"]
                                   or len(parent["blocks"]) != first["own"]):
                raise ValueError(f"Exact owner center round trip changed candidate membership: {name}")
        dest = args.out / "builds" / arm
        results["builds"][arm] = dict(
            parent=archive.json_output(dest / f"{name}-parent.json", parent),
            filtered=archive.json_output(dest / f"{name}-filtered.json", filtered))
        if atlas is not None and arm in TEXTURE_ARMS:
            material, witnesses, coverage = archive.stage_material(
                rgb, parent, filtered, fields, cache, cached, atlas, state[0].logits, state[2]["materials"])
            decoded = material["extra-faces"]
            if arm == SOURCE and identity(decoded) != identity(saved_texture):
                raise ValueError(f"Source full texture parity failed: {name}")
            row, _ = evaluate_build(decoded, owners, visible, truth, shift, words, categories)
            results["texture"][arm] = dict(row, source_crops=coverage)
            results["builds"][arm]["texture"] = archive.json_output(dest / f"{name}-texture.json", decoded)
            results["builds"][arm]["material_witnesses"] = archive.json_output(dest / f"{name}-witnesses.json", witnesses)
    return results


def summarize(rows):
    groups = {"All tiers": rows, **{title: [r for r in rows if r["tier"] == tier] for tier, title in TIERS.items()}}
    result = {}
    for title, group in groups.items():
        reach = Counter()
        shapes = defaultdict(Counter)
        for row in group:
            reach.update({key: n for key, n in row["reach"].items() if key != "shape_counts"})
            for stage, counts in row["reach"]["shape_counts"].items():
                shapes[stage].update(counts)
        result[title] = dict(frames=len(group), families=len({r["family"] for r in group}),
                             reach=reach, reach_shapes=shapes,
                             **{key: pooled(group, key) for key in ("arms", "parents", "texture", "known_origin")})
    return result


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "train", "validation", "cache", "out"):
        parser.add_argument(f"--{key}", required=True, type=Path)
    parser.add_argument("--scope", choices=("fixed", "all"), required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu",
                        help="Device for the two archived neural forwards")
    parser.add_argument("--texture", action="store_true", help="Replay unchanged texture policy on fixed cases")
    args = parser.parse_args()
    if args.texture and args.scope != "fixed":
        parser.error("Texture replay is bounded to the fixed sample")
    tick = perf_counter()
    torch.set_num_threads(1)
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("The archived CUDA prediction device is unavailable")
    entries = cohort(args.root, args.validation, "validation")
    if len(entries) != 108 or Counter(r["tier"] for r in entries) != {tier: 36 for tier in TIERS}:
        raise ValueError("Expected the 108-frame V2 validation manifest")
    panel = choose(entries, 2)
    categories = catalog(args.root, entries + choose(cohort(args.root, args.train, "train"), 6))
    cache = args.cache / "charts"
    cache_doc, source_doc = cache / "receipt.json", args.cache / "source/receipt.json"
    score_doc = args.cache / "report/scores.json"
    charts, source, scores = map(archive.read, (cache_doc, source_doc, score_doc))
    if (not charts["complete"] or not source["complete"] or charts["label_access"] or source["label_access"]
            or source["source_chart_sha256"] != digest(cache_doc) or scores["source_receipt_sha256"] != digest(source_doc)
            or scores["manifest_sha256"] != digest(args.validation)):
        raise ValueError("Frozen V2 hybrid source evidence contracts do not match")
    chart_by_id, source_by_id, score_by_id = ({r["id"]: r for r in receipt["frames"]} for receipt in (charts, source, scores))
    if chart_by_id.keys() != source_by_id.keys() or source_by_id.keys() != score_by_id.keys():
        raise ValueError("Frozen cache artifacts differ in membership")
    args.out.mkdir(parents=True, exist_ok=False)
    state = archive.load(args.device)
    atlas = archive.PatternAtlas(archive.ATLAS, set(state[2]["materials"])) if args.texture else None
    rows = []
    for entry in (panel if args.scope == "fixed" else entries):
        name = entry["id"]
        row = evaluate_frame(args, entry, source_by_id[name], score_by_id[name], chart_by_id[name],
                             cache, state, atlas, categories)
        rows.append(row)
        print(f"{len(rows)} {name} owned after filter: " +
              ", ".join(f"{arm}={r['own']}" for arm, r in row["arms"].items()), flush=True)
    receipt = dict(
        scope=args.scope, fixed_examples=[r["id"] for r in panel], arms=ARM_DESCRIPTIONS,
        manifest_sha256=digest(args.validation), chart_receipt_sha256=digest(cache_doc),
        source_receipt_sha256=digest(source_doc), source_scores_sha256=digest(score_doc),
        model_hashes=archive.PINNED_CAMERA_FILES, code_sha256=digest(Path(__file__)),
        code_revision=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        device=args.device, gpu=torch.cuda.get_device_name() if args.device == "cuda" else None,
        torch=str(torch.__version__), seconds=perf_counter()-tick,
        network_forward_seconds=sum(boundary.network_seconds for boundary in state[:2]),
        network_boundary_seconds=sum(boundary.boundary_seconds for boundary in state[:2]),
        metrics="Each arm uses its own unfiltered parent's best coordinate-overlap shift, held fixed for the filter and texture. Known-origin rows are separate.",
        summary=summarize(rows), frames=rows)
    archive.write(args.out / "scores.json", receipt)


if __name__ == "__main__":
    main()
