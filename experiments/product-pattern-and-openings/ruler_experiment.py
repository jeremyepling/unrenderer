"""Compare the on-disk metric ruler with a source-only atlas period and phase check."""

import argparse
from collections import Counter
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
from PIL import Image
import torch

import ruler_local as local_ruler
import ruler_pattern as pattern
from evaluation.calibrated_depth_pilot import invert, medians, predicted_fields, reference_groups, score_build, substitute_depth
from evaluation.depth_prior_pilot import budget_filters, fixed_score
from evaluation.front100_camera_ruler import ruler_depth
from evaluation.front100_ruler_chart_validation import (
    FULL_BLOCK_LABEL_SCHEMA, classify, observe, project_chart, reference_geometry,
)
from evaluation.front100_ruler_multiplier import AFFINE, ARMS, INTERCEPT, MULTIPLIER, metric_multiplier
from evaluation.image_depth_calibration import load_frozen
from evaluation.material_swap import fingerprint
from evaluation.native_scale_chart_audit import NATIVE_LABEL_SCHEMA, good_metric
from evaluation.native_scale_panel import NONSEALED, check
from evaluation.texture_metric_scale import chart_convention, estimate_metric_scale, read, write_receipt
from evaluation.v1_hybrid_pilot import winner_support
from evaluation.wide_normal_pose import choose_wide_rotation
from training.dataset import digest, frame
from unrenderer.camera_relative import build_from_centers


WORKSPACE = Path("C:/code/minecraft")
PRIOR = WORKSPACE / "unrenderer/runs/product-camera-texture-36"
TRANSFER = WORKSPACE / "unrenderer/runs/product-pattern-and-openings-36/transfer"
TRIGGERS = WORKSPACE / "unrenderer/runs/product-pattern-and-openings-36/transfer-triggers"
NATIVE = WORKSPACE / "unrenderer-worktrees/specialist-evidence/runs/native-scale-panel"
NATIVE_PANEL_PATH = Path(__file__).resolve().parents[1] / "specialist-evidence/native-scale-panel.json"
CAMERA = WORKSPACE / "unrenderer-worktrees/camera-relative/runs/camera-pilot"
FIT = WORKSPACE / "unrenderer-worktrees/specialist-evidence/datasets/camera-relative/train.json"
ATLAS = WORKSPACE / "workspace/artifacts/reconstruction-fixtures/floating-front-100-v1-java26.3/atlas"
ROOT = Path("D:/MinecraftDatasets/visible-block-training-v1")
PATTERN = "verified_pattern_multiplier"
RANK = "verified_ruler_selection"
ALL_ARMS = (*ARMS, PATTERN, RANK)
FROZEN_RECEIPTS = {
    PRIOR: ("b4215818351ba4409f8f440ef33215f5a040a6156d3f43a022108f125a45f82e",
            "5000cca5489fc603881a89536403105fc8bbefde37f26cf569a722bc7db57bb4",
            "fa2b702aaf7132b637623d26d557227a785d987189a936652bdf3f8bff90f8d0"),
    TRANSFER: ("b0c1e9b498faccc54db4ddc6846efdf3ea3c8e5a0013818f505c221b1ecfc128",
               "7f7425500986e59b5b3845b1f99f8c4d6eb05de12d37ba3c07d8259c351c48ad",
               "cbbd1b0ce30110bf248836b2d2269f155c6885ee3b594618fb86ae1d037fdaa7"),
    TRIGGERS: ("c04bc87a456bd07d918a8adeaa4e6110d4bc36d8787f77d643c63d92fb59bdf0",
               "3eb71762905597ab64d56383a00509ad23d823f1e5b9dc351fb108c308eec465",
               "9d5762711d12e8abd3dcad5504135192fa7bf1c97d22732ced87622c8afb746e"),
    NATIVE: ("65ccd49fef29cfcb4c540f7e91e3febda6fa3ac25673e5bbce12bf1e4fd113b0",
             "6ef37636685f7cffee0141a1f3ab114547933613168e87d08bc59494c65be18f",
             "4d24ee066a39e976f4510fab34df6c109000f06c89371b94221668c1190e3bbd"),
}
ATLAS_HASH = "49b477fbfe5f2171c2529e3ffe1722f09fee5a094de2b6b99831512b8601c950"
FIT_HASH = "e9a61164ddc1024ca535bfb65849b75fe7f6fe95353e6db813e5dfd693986c75"
PHASE_LIMIT = .15


def stage(root, entry, cache, cached, frozen, atlas, local_abstentions):
    name = entry["id"]
    if entry["split"] not in NONSEALED or Path(name).name != name or name in (".", ".."):
        raise ValueError("Only the predeclared development frames are allowed")
    rgb = root / "frames" / name / "rgb.png"
    check(rgb, entry["files"]["rgb.png"])
    chart_file = cache / name / "charts.json"
    field = cache / f"{name}.npz"
    check(chart_file, cached["charts_sha256"])
    check(field, cached["field_sha256"])
    packet = read(chart_file)
    chart_convention(packet, entry["files"]["rgb.png"])
    if packet["atlas_sha256"] != ATLAS_HASH or entry["files"]["rgb.png"] != cached["rgb_sha256"]:
        raise ValueError(f"Chart atlas or RGB provenance differs on {name}")

    with Image.open(rgb) as image:
        source = pattern.gray(image.convert("RGB"))
    charts = packet["charts"]
    fits = [pattern.fit_pattern(chart, source, atlas) for chart in charts]
    model, reader, saved, rays, calibration = frozen
    intrinsic = np.asarray(saved["intrinsic"])
    projections = [project_chart(chart, intrinsic) for chart in charts]
    with np.load(field, allow_pickle=False) as data:
        normals = data["normal"]
        raw = data["depth"].astype(np.float64)
    ids, confidence, _, learned, valid, ray, initial_rotation = predicted_fields(rgb, model, reader, saved, rays)
    affine = substitute_depth(raw, learned, valid, calibration)[0]["v1_global_affine"]
    slope, intercept = calibration["global_affine"]
    clip = calibration["clip_depth_blocks"]
    wide, pose_choice = choose_wide_rotation(initial_rotation, normals, valid)

    def gate(selected_charts):
        return estimate_metric_scale(dict(packet, charts=selected_charts), raw.astype(np.float32), intrinsic,
                                     slope, intercept, valid=valid)

    old = gate(charts)
    verified = [(chart, fit["best"]) for chart, fit in zip(charts, fits, strict=True) if fit["reason"] == "verified"]
    adjusted = [pattern.adjusted_chart(chart, offer) for chart, offer in verified]
    ranked = [chart for chart, _ in verified]
    pattern_gate, rank_gate = gate(adjusted), gate(ranked)
    old_multiplier, control = metric_multiplier(affine, valid, slope, intercept, clip, old)
    depths = {AFFINE: affine, INTERCEPT: ruler_depth(affine, raw, valid, slope, old), MULTIPLIER: old_multiplier}
    decisions = {arm: dict(gate=decision, source_used=decision["applied"])
                 for arm, decision in ((PATTERN, pattern_gate), (RANK, rank_gate))}
    for arm, decision in decisions.items():
        depths[arm], decision["multiplier"] = (metric_multiplier(affine, valid, slope, intercept, clip, decision["gate"])
                                                if decision["source_used"] else (old_multiplier, control))
    local_receipt, local_mask = None, None
    if local_abstentions:
        local_depths, local_mask, local_receipt = local_ruler.depths_from_chart(
            charts, fits, old, old_multiplier, affine, raw, valid, intrinsic, calibration)
        depths.update(local_depths)

    builds, support = {}, {}
    for arm, depth in depths.items():
        centers = invert(ray, depth, wide)
        if not np.array_equal(valid, (ids > 0) & np.isfinite(confidence) & np.isfinite(centers).all(-1)):
            raise ValueError(f"{arm} changed the frozen foreground on {name}")
        builds[arm] = build_from_centers(centers, ids, confidence, saved["materials"])
        support[arm] = winner_support(builds[arm], centers, ids, confidence)
    budget, filtered, _ = budget_filters(builds, support)
    capped = {arm: filtered[arm]["equal_output_count"] for arm in builds}
    return dict(entry=entry, fits=fits, charts=charts, projections=projections, builds=builds, capped=capped,
                prior_ruler=old, prior_multiplier=control, decisions=decisions, budget=budget, pose_choice=pose_choice,
                local_receipt=local_receipt, local_mask=local_mask, depths=depths if local_abstentions else None, valid=valid,
                chart_sha256=cached["charts_sha256"], field_sha256=cached["field_sha256"],
                hashes={arm: fingerprint(build) for arm, build in builds.items()})


def reference_uv(chart, observations, labels, visible, geometry, owners):
    """Measured owner centers on the same signed dominant plane, with first-hit support."""
    _, _, _, faces = geometry
    counts = Counter()
    for _, plane in {row[:2] for row in observations}:
        counts[plane] += 1
    if not counts:
        return np.empty((0, 2))
    plane = max(counts, key=lambda value: (counts[value], value))
    normal_world = np.asarray(plane[0])
    blocks = {block["id"]: block for face, block in visible.items() if faces[face][0] == plane}
    ids = sorted({row[0] for row in observations if row[1] == plane})
    xyz = np.asarray([blocks[ident]["xyz_world"] for ident in ids]) + .5 + .5 * normal_world
    camera = labels["camera"]
    coords = (xyz - camera["eye_world"]) @ np.asarray(camera["world_to_camera_rotation"]).T
    pixel = coords @ np.asarray(camera["K"]).T
    pixel = pixel[:, :2] / pixel[:, 2, None]
    xy = np.floor(pixel).astype(int)
    height, width = owners.shape
    observed = np.array([0 <= x < width and 0 <= y < height and int(owners[y, x]) in visible
                         and visible[int(owners[y, x])]["id"] == ident and faces[int(owners[y, x])][0] == plane
                         for (x, y), ident in zip(xy, ids, strict=True)])
    raw_h = np.asarray(chart["H"])
    return pattern.project(pixel[observed], np.linalg.inv(raw_h))


def offer_score(offer, observations, uv):
    pitch, phase = offer["pitch"], np.asarray(offer["phase_uv"])
    # Scale and phase are measured against identical photographed owner samples for all offers.
    adjusted = [(owner, plane, error + face_depth * (1 / pitch - 1), ratio / pitch, trusted)
                for owner, plane, error, ratio, trusted, face_depth in observations]
    metric = classify(adjusted)
    phase_offsets = (uv - phase) / pitch - .5
    residuals = np.abs(phase_offsets - np.round(phase_offsets))
    phase_error = np.median(np.max(residuals, axis=1)) if len(uv) else None
    return dict(pitch=pitch, phase_uv=phase.tolist(), metric=metric, pitch_good=good_metric(metric),
                phase_owner_count=len(uv), phase_error_blocks=float(phase_error) if len(uv) else None,
                pitch_phase_good=bool(good_metric(metric) and len(uv) >= 6 and phase_error <= PHASE_LIMIT))


def reference_charts(case, owners, visible, labels, geometry):
    output = []
    eye, forward, _, _ = geometry
    center_by_owner = {block["id"]: ((np.asarray(block["xyz_world"]) + .5 - eye) @ forward) for block in visible.values()}
    for chart, fitted, projection in zip(case["charts"], case["fits"], case["projections"], strict=True):
        counts, rows = observe(projection, owners, visible, geometry) if projection is not None else (Counter(), [])
        trusted = [row for row in rows if row[4]]
        uv = reference_uv(chart, trusted, labels, visible, geometry, owners)
        normal_z = projection[0][2] if projection is not None else 0.
        observed = [(*row, row[2] + center_by_owner[row[0]] + .5 * normal_z) for row in trusted]
        baseline = offer_score(dict(pitch=1., phase_uv=[0, 0]), observed, uv)
        offered = [offer_score(offer, observed, uv) for offer in fitted["offers"]]
        best = (next(row for row in offered if row["pitch"] == fitted["best"]["pitch"])
                if fitted["offers"] else None)
        effective = best if fitted["reason"] == "verified" else baseline
        output.append(dict(id=chart["id"], method=chart["method"], counts=dict(counts), fit=fitted["reason"],
                           incumbent=baseline, pattern_top=best, effective=effective, offers=offered,
                           incumbent_eligible=next(row["reason"] for row in case["prior_ruler"]["charts"]
                                                   if row["id"] == chart["id"]) == "eligible",
                           incumbent_used=case["prior_ruler"]["applied"] and chart["id"] in case["prior_ruler"]["eligible_chart_ids"],
                           pattern_used=case["decisions"][PATTERN]["source_used"] and
                           chart["id"] in case["decisions"][PATTERN]["gate"]["eligible_chart_ids"],
                           ranking_used=case["decisions"][RANK]["source_used"] and
                           chart["id"] in case["decisions"][RANK]["gate"]["eligible_chart_ids"]))
    return output


def reference_local_depth(case, owners, visible, camera):
    expected, groups = reference_groups(owners, visible, camera, case["valid"])
    support = case["local_mask"].ravel()
    any_support = np.asarray([support[group].any() for group in groups])
    all_support = np.asarray([support[group].all() for group in groups])
    stats = {}
    for arm in (MULTIPLIER, *local_ruler.ARMS):
        errors = np.abs(medians(case["depths"][arm], groups) - expected)
        subsets = {"all": np.ones_like(expected, dtype=bool), "any_local_support": any_support,
                   "only_local_support": all_support, "no_local_support": ~any_support}
        stats[arm] = {name: dict(owners=int(mask.sum()), absolute_error_blocks=float(errors[mask].sum()),
                                 half_block_hits=int((errors[mask] <= .5).sum())) for name, mask in subsets.items()}
    return stats


def evaluate(root, case, incumbent, intrinsic, prior_dir, fit_families):
    entry = case["entry"]
    rgb, owners, visible = frame(root, entry, entry["split"])
    labels = read(rgb.with_name("labels.json"))
    if (labels["schema"] != NATIVE_LABEL_SCHEMA or set(labels["block_kinds"]) != {"full_cube"}
            or not np.allclose(labels["camera"]["K"], intrinsic, atol=.005, rtol=0)):
        raise ValueError(f"Incompatible full-cube labels on {entry['id']}")
    labels = dict(labels, schema=FULL_BLOCK_LABEL_SCHEMA)
    geometry = reference_geometry(labels["camera"], labels)
    truth = {tuple(block["xyz_world"]): block["block_id"] for block in visible.values()}
    if len(truth) != entry["visible_blocks"]:
        raise ValueError(f"Visible truth differs from the audited frame: {entry['id']}")
    fit_seen = entry["family"] in fit_families
    if "fit_family_overlap" in incumbent and incumbent["fit_family_overlap"] != fit_seen:
        raise ValueError(f"Archived fitting-family overlap does not replay on {entry['id']}")
    if "build_sha256" in incumbent:
        expected_hashes = incumbent["build_sha256"]
        expected_metrics = incumbent["scores"]["ordinary"]
        source_matches = (case["prior_ruler"] == incumbent["ruler"] and case["pose_choice"] == incumbent["wide_pose"])
    else:
        expected_hashes = {arm: fingerprint(read(prior_dir / "builds" / name / f"{entry['id']}.json"))
                           for arm, name in ((AFFINE, "affine"), (MULTIPLIER, "multiplier"))}
        expected_metrics = {AFFINE: incumbent["affine"], MULTIPLIER: incumbent["multiplier"]}
        source_matches = (case["prior_ruler"]["applied"] == incumbent["ruler"]["ruler_applied"] and
                          case["prior_ruler"]["anchor_count"] == incumbent["ruler"]["ruler_anchor_count"] and
                          case["prior_ruler"]["reason"] == incumbent["ruler"]["ruler_reason"] and
                          case["prior_multiplier"]["multiplier"] == incumbent["ruler"]["multiplier"])
    if not source_matches or any(case["hashes"][arm] != expected for arm, expected in expected_hashes.items()):
        raise ValueError(f"Frozen source controls failed exact replay on {entry['id']}")
    modes = {name: {} for name in ("ordinary", "common_count", "affine_shift")}
    for arm, build in case["builds"].items():
        old = next((other for other in modes["ordinary"] if case["hashes"][other] == case["hashes"][arm]
                    and case["capped"][other] == case["capped"][arm]), None)
        if old:
            for metrics in modes.values():
                metrics[arm] = metrics[old]
            continue
        row = score_build(entry, build, owners, visible)
        modes["ordinary"][arm] = row
        modes["common_count"][arm] = fixed_score(entry, case["capped"][arm], owners, visible, truth, row["registration"])
        base_shift = modes["ordinary"][AFFINE]["registration"]
        modes["affine_shift"][arm] = fixed_score(entry, build, owners, visible, truth, base_shift)
    if any(dict(modes["ordinary"][arm], registration=list(modes["ordinary"][arm]["registration"]))
           != expected for arm, expected in expected_metrics.items()):
        raise ValueError(f"Frozen ordinary scored controls failed replay on {entry['id']}")
    depth = (reference_local_depth(case, owners, visible, labels["camera"])
             if case["local_receipt"] and case["local_receipt"]["applied"] else None)
    return dict(id=entry["id"], family=entry["family"], fit_seen=fit_seen,
                placement=modes, charts=reference_charts(case, owners, visible, labels, geometry),
                local=case["local_receipt"], local_depth=depth,
                decisions={arm: decision["source_used"] for arm, decision in case["decisions"].items()})


def pooled(scores):
    counts = {name: sum(score[name] for score in scores)
              for name in ("correct", "correct_id", "own", "own_id", "missing", "extras")}
    denom = 2 * counts["correct"] + counts["missing"] + counts["extras"]
    return dict(**counts, placement_f1=2 * counts["correct"] / denom, typed_f1=2 * counts["correct_id"] / denom)


def local_summary(rows):
    applied = [row for row in rows if row["local"]["applied"]]
    compared = (MULTIPLIER, *local_ruler.ARMS)
    chosen = []
    for row in rows:
        scores = row["placement"]["ordinary"]
        best = max(compared, key=lambda arm: tuple(scores[arm][key] for key in ("own_id", "own", "correct_id", "correct"))
                   + (-scores[arm]["extras"],))
        chosen.append((row["id"], best, scores[best]))
    diagnostics = {}
    if applied:
        groups = applied[0]["local_depth"][MULTIPLIER]
        for arm in compared:
            stats = [row["local_depth"][arm] for row in applied]
            arm_summary = {}
            for group in groups:
                counts = {key: sum(s[group][key] for s in stats) for key in groups[group]}
                n = counts["owners"]
                arm_summary[group] = dict(**counts, mae_blocks=counts["absolute_error_blocks"] / n if n else None)
            diagnostics[arm] = arm_summary
    return dict(applied=len(applied), reasons=Counter(row["local"]["reason"] for row in rows),
                applied_only={arm: pooled([row["placement"]["ordinary"][arm] for row in applied])
                              for arm in compared} if applied else {},
                depth_on_applied=diagnostics,
                reference_best_alternative={"frames": Counter(best for _, best, _ in chosen),
                                            "scores": pooled([score for _, _, score in chosen]),
                                            "choices": {ident: arm for ident, arm, _ in chosen if arm != MULTIPLIER}})


def summarize(rows):
    charts = [chart for row in rows for chart in row["charts"]]
    pitch = {}
    for method in ("incumbent", "pattern_top", "effective"):
        choices = [chart[method] for chart in charts if chart[method] is not None]
        pitch[method] = dict(charts=len(choices),
                             harmonics=Counter(str(choice["metric"]["harmonic_signature"]) for choice in choices),
                             pitch_good=sum(choice["pitch_good"] for choice in choices),
                             phase_evaluable=sum(choice["phase_owner_count"] >= 6 for choice in choices),
                             pitch_phase_good=sum(choice["pitch_phase_good"] for choice in choices))
    coverage = {}
    for support, method in (("incumbent_used", "incumbent"), ("pattern_used", "effective"), ("ranking_used", "incumbent")):
        used = [chart[method] for chart in charts if chart[support]]
        coverage[support] = dict(charts=len(used), pitch_good=sum(choice["pitch_good"] for choice in used),
                                 pitch_phase_good=sum(choice["pitch_phase_good"] for choice in used),
                                 frames=sum(any(chart[support] for chart in row["charts"]) for row in rows))
    oracle = [dict(pitch_good=any(offer["pitch_good"] for offer in [c["incumbent"], *c["offers"]]),
                   pitch_phase_good=any(offer["pitch_phase_good"] for offer in [c["incumbent"], *c["offers"]]))
              for c in charts]
    placement = {}
    for mode in rows[0]["placement"]:
        placement[mode] = {}
        for arm in rows[0]["placement"][mode]:
            scores = [row["placement"][mode][arm] for row in rows]
            placement[mode][arm] = pooled(scores)
    return dict(frames=len(rows), charts=len(charts), fit_reasons=Counter(chart["fit"] for chart in charts),
                pitch=pitch, source_used=coverage,
                available=dict(incumbent_good_chart_frames=sum(any(c["incumbent"]["pitch_good"] for c in row["charts"]) for row in rows),
                               incumbent_good_chart_frames_after_gate=sum(any(c["incumbent"]["pitch_good"] and c["incumbent_used"] for c in row["charts"]) for row in rows),
                               oracle_pitch_good=sum(row["pitch_good"] for row in oracle),
                               oracle_pitch_phase_good=sum(row["pitch_phase_good"] for row in oracle)),
                placement=placement, local=local_summary(rows) if rows[0]["local"] is not None else None)


def run(args):
    started = perf_counter()
    cache = args.prior / "charts"
    panel_path = NATIVE_PANEL_PATH if args.prior == NATIVE else args.prior / "panel.json"
    cache_path = cache / "receipt.json"
    frozen_receipts = FROZEN_RECEIPTS.get(args.prior)
    if frozen_receipts:
        check(panel_path, frozen_receipts[0])
        check(cache_path, frozen_receipts[1])
    check(args.atlas / "atlas.png", ATLAS_HASH)
    check(args.fit_manifest, FIT_HASH)
    fit_families = {entry["family"] for entry in read(args.fit_manifest)["frames"]}
    entries = read(panel_path)["frames"]
    cache_receipt = read(cache_path)
    cached = {row["id"]: row for row in cache_receipt["frames"]}
    panel_hash = digest(panel_path)
    if (not cache_receipt["complete"] or len(entries) != args.expect_frames or cache_receipt["snapshot_sha256"] != panel_hash
            or set(cached) != {entry["id"] for entry in entries}):
        raise ValueError("Cache does not match the complete frozen panel")
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    frozen = load_frozen(args.camera_run)[:5]
    atlas = pattern.Atlas(args.atlas)
    cases, source_rows = [], []
    arms = (*ALL_ARMS, *local_ruler.ARMS) if args.local_abstentions else ALL_ARMS
    for arm in arms:
        (args.out / "builds" / arm).mkdir(parents=True, exist_ok=True)
    for index, entry in enumerate(entries, 1):
        with torch.inference_mode():
            case = stage(args.root, entry, cache, cached[entry["id"]], frozen, atlas, args.local_abstentions)
        cases.append(case)
        for arm, build in case["builds"].items():
            target = args.out / "builds" / arm / f"{entry['id']}.json"
            target.write_text(json.dumps(build, separators=(",", ":")) + "\n", encoding="utf-8")
        source_rows.append(dict(id=entry["id"], rgb_sha256=entry["files"]["rgb.png"],
                                chart_sha256=case["chart_sha256"], field_sha256=case["field_sha256"],
                                decisions=case["decisions"], builds=case["hashes"], budget=case["budget"], local=case["local_receipt"],
                                charts=[dict(id=chart["id"], **fitted) for chart, fitted in zip(case["charts"], case["fits"], strict=True)]))
        print(f"Staged {index}/{len(entries)} {entry['id']}", flush=True)
    provenance = dict(panel_sha256=panel_hash, cache_sha256=digest(cache_path), atlas_sha256=ATLAS_HASH,
                      atlas_index_sha256=digest(args.atlas / "atlas.json"), camera_sha256=digest(args.camera_run / "camera.pt"),
                      baseline_sha256=digest(args.camera_run / "baseline.pt"), calibration_sha256=digest(args.camera_run / "calibrated-depth.json"),
                      experiment_sha256=digest(Path(__file__)), pattern_sha256=digest(Path(pattern.__file__)),
                      local_sha256=digest(Path(local_ruler.__file__)) if args.local_abstentions else None,
                      fit_sha256=FIT_HASH, scoring_code_sha256=digest(Path(score_build.__code__.co_filename)),
                      device="cpu", python=sys.version.split()[0], numpy=np.__version__, torch=str(torch.__version__))
    source_time = perf_counter() - started
    source_receipt = args.out / "source.json"
    write_receipt(source_receipt, dict(provenance=provenance, seconds=source_time, frames=source_rows))

    score_path = args.prior / "scores.json"
    if frozen_receipts:
        check(score_path, frozen_receipts[2])
    prior = {row["id"]: row for row in read(score_path)["frames"]}
    if set(prior) != {entry["id"] for entry in entries}:
        raise ValueError("Saved control scores do not cover the exact staged frames")
    intrinsic = np.asarray(frozen[2]["intrinsic"])
    results = []
    for case in cases:
        name = case["entry"]["id"]
        results.append(evaluate(args.root, case, prior[name], intrinsic, args.prior, fit_families))
        print(f"Scored {len(results)}/{len(entries)} {name}", flush=True)
    groups = dict(all=summarize(results))
    if excluded := [row for row in results if not row["fit_seen"]]:
        groups["fit_family_disjoint"] = summarize(excluded)
    compact = dict(provenance=dict(provenance, source_receipt_sha256=digest(source_receipt), prior_scores_sha256=digest(score_path)),
                   source_seconds=source_time, score_seconds=perf_counter() - started - source_time, groups=groups)
    write_receipt(args.out / "scores.json", dict(compact, frames=results))
    write_receipt(args.out / "summary.json", compact)
    print(json.dumps(groups["all"], indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--prior", type=Path, default=PRIOR)
    parser.add_argument("--camera-run", type=Path, default=CAMERA)
    parser.add_argument("--fit-manifest", type=Path, default=FIT)
    parser.add_argument("--atlas", type=Path, default=ATLAS)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--expect-frames", type=int, default=36)
    parser.add_argument("--local-abstentions", action="store_true")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
