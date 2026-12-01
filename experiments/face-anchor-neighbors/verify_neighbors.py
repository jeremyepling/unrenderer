"""Rank unobserved exact-anchor slots using cached RGB depth and normals."""

import argparse
from collections import Counter
from itertools import product
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image

from proposals import UNIT, homography, project
from run import PANEL_SHA, SOURCE_SHA, check, read, write
from training.dataset import digest


CACHE_SHA = "5000cca5489fc603881a89536403105fc8bbefde37f26cf569a722bc7db57bb4"
GRADES_SHA = "2109ab449c76480864e0d0e28aea0b9d6a9705fc6c57269218c3a9026aed27e7"
SAMPLE_UV = np.array(list(product((.25, .50, .75), repeat=2)))
STRIDE = 4
FIRST_SAMPLE_CENTER = 2.5
MIN_SAMPLES = 5
WITNESS_NORMAL_COSINE = np.sqrt(3) / 2
MIN_RECIPROCAL_W_DELTA = 1e-6
BUDGETS = (1, 4)
ARMS = ("rgb_geometry", "seam_only", "distance_only")


def field_samples(depth, normals, image_xy):
    """Interpolate at native pixel centers 2.5, 6.5, ... in each axis."""
    grid = (image_xy - FIRST_SAMPLE_CENTER) / STRIDE
    height, width = depth.shape
    inside = np.isfinite(grid).all(axis=1) & (grid >= 0).all(axis=1)
    inside &= (grid < [width - 1, height - 1]).all(axis=1)
    grid = grid[inside]
    indices = np.floor(grid).astype(int)
    frac_x, frac_y = (grid - indices).T
    x, y = indices.T
    weights = np.stack(((1 - frac_x) * (1 - frac_y), frac_x * (1 - frac_y),
                        (1 - frac_x) * frac_y, frac_x * frac_y), axis=1)
    sample_x = np.stack((x, x + 1, x, x + 1), axis=1)
    sample_y = np.stack((y, y, y + 1, y + 1), axis=1)
    depth_values = (weights * depth[sample_y, sample_x]).sum(axis=1)
    vectors = (weights[..., None] * normals[sample_y, sample_x]).sum(axis=1)
    lengths = np.linalg.norm(vectors, axis=1)
    good = np.isfinite(depth_values) & np.isfinite(lengths) & (lengths > 1e-8)
    return image_xy[inside][good], depth_values[good], vectors[good] / lengths[good, None]


def sample_slot(depth, normals, matrix, reciprocal_w, offset):
    xy, values, vectors = field_samples(depth, normals, project(matrix, SAMPLE_UV + offset))
    if len(values) < MIN_SAMPLES:
        return None
    q = xy @ reciprocal_w[:2] + reciprocal_w[2]
    return q, values, vectors


def fit_witnesses(anchor, witnesses):
    q, values, normals = anchor
    normal = np.median(normals, axis=0)
    length = np.linalg.norm(normal)
    if length <= 1e-8:
        return None
    normal /= length
    q_center = float(np.median(q))
    depth_center = float(np.median(values))
    slopes = []
    for witness in witnesses:
        if witness is None:
            continue
        witness_q, witness_depth, witness_normals = witness
        delta = np.median(witness_q) - q_center
        if (abs(delta) > MIN_RECIPROCAL_W_DELTA
                and np.median(witness_normals @ normal) >= WITNESS_NORMAL_COSINE):
            slopes.append((np.median(witness_depth) - depth_center) / delta)
    slope = max(0., float(np.median(slopes))) if slopes else 0.
    return dict(normal=normal, q_center=q_center, depth_center=depth_center,
                slope=slope, secants=len(slopes))


def score_frame(packet, depth, normals):
    exact = packet["arms"]["exact_unit_quad"]
    archived = [row["offset"] for row in packet["arms"]["archived_chart_observed"] if row.get("archived")]
    observed = set(map(tuple, archived))
    valid = {tuple(row["offset"]): row for row in exact if row["status"] == "valid"}
    missing = {offset: row for offset, row in valid.items() if offset not in observed}
    grid = homography(UNIT, np.asarray(packet["oracle_input_quad"]))
    reciprocal_w = np.linalg.inv(grid)[2]
    sample = {offset: sample_slot(depth, normals, grid, reciprocal_w, offset)
              for offset in [(0, 0), *valid]}
    left, right = np.nanpercentile(depth, [10, 90])
    span = float(right - left)
    anchor = sample[(0, 0)]
    reference = fit_witnesses(anchor, (sample[slot] for slot in valid if slot in observed)) if anchor else None
    rows = []
    for offset, proposal in missing.items():
        row = {key: proposal[key] for key in ("offset", "quad", "rgb_score")}
        row["status"] = "eligible"
        if reference is None:
            row["status"] = "insufficient_anchor_samples"
        elif not np.isfinite(span) or span <= 1e-8:
            row["status"] = "flat_depth_field"
        elif sample[offset] is None:
            row["status"] = "insufficient_candidate_samples"
        else:
            q, values, vectors = sample[offset]
            expected = reference["depth_center"] + reference["slope"] * (q - reference["q_center"])
            residual = float(np.median(np.abs(values - expected)) / span)
            normal_loss = float(np.median(1 - np.clip(vectors @ reference["normal"], -1, 1)))
            row.update(score=residual + normal_loss, depth_error=residual, normal_loss=normal_loss,
                       samples=len(values))
        rows.append(row)
    if reference is not None:
        reference["normal"] = reference["normal"].tolist()
    eligible = [row for row in rows if row["status"] == "eligible"]
    ranking = {
        "rgb_geometry": [row["offset"] for row in sorted(eligible, key=lambda row: row["score"])],
        "seam_only": [row["offset"] for row in sorted(eligible, key=lambda row: -row["rgb_score"])],
        "distance_only": [row["offset"] for row in sorted(eligible, key=lambda row: (
            max(map(abs, row["offset"])), sum(map(abs, row["offset"])), row["offset"]))],
    }
    return dict(archived_offsets=archived, candidates=rows, ranking=ranking,
                reference=reference, depth_span=span if np.isfinite(span) else None)


def source_phase(args, panel):
    start = perf_counter()
    archived = read(check(args.material / "source-receipt.json", SOURCE_SHA))
    charts = args.charts or Path(archived["paths"]["charts"])
    cache = read(check(charts / "receipt.json", CACHE_SHA))
    if not archived["complete"] or archived["label_access"] or not cache["complete"]:
        raise ValueError("Expected complete frozen RGB receipts")
    if archived["panel_sha256"] != PANEL_SHA or cache["snapshot_sha256"] != PANEL_SHA:
        raise ValueError("Cache and archive must use the frozen product panel")
    source_rows = {row["id"]: row for row in archived["frames"]}
    cache_rows = {row["id"]: row for row in cache["frames"]}
    (args.out / "source").mkdir(parents=True, exist_ok=False)
    frames = []
    for entry in panel["frames"][:args.prefix]:
        name = entry["id"]
        if entry["split"] not in {"train", "validation"} or Path(name).name != name:
            raise ValueError(f"Expected frozen development ID: {name}")
        proposal_path = args.oracle / "proposals" / f"{name}.json"
        if not proposal_path.is_file():
            frames.append(dict(id=name, availability="no_oracle_anchor"))
            continue
        rgb_sha = entry["files"]["rgb.png"]
        archive_row, cache_row = source_rows[name], cache_rows[name]
        fields_sha = archive_row["fields_sha256"]
        if (archive_row["rgb_sha256"], cache_row["rgb_sha256"], cache_row["field_sha256"]) != (
                rgb_sha, rgb_sha, fields_sha):
            raise ValueError(f"RGB field receipt mismatch: {name}")
        rgb_path = check(args.dataset / "frames" / name / "rgb.png", rgb_sha)
        with Image.open(rgb_path) as rgb, np.load(
                check(charts / f"{name}.npz", fields_sha), allow_pickle=False) as fields:
            depth = fields["depth"]
            normals = fields["normal"]
            if rgb.size != (STRIDE * depth.shape[1], STRIDE * depth.shape[0]) or normals.shape != (*depth.shape, 3):
                raise ValueError(f"Cached field/image size mismatch: {name}")
            result = score_frame(read(proposal_path), depth, normals)
        output = args.out / "source" / f"{name}.json"
        write(output, dict(id=name, **result))
        frames.append(dict(id=name, availability="scored", artifact_sha256=digest(output),
                           proposals_sha256=digest(proposal_path), rgb_sha256=rgb_sha, fields_sha256=fields_sha))
        print(f"{len(frames):02d} {name}: {len(result['ranking']['rgb_geometry'])}/{len(result['candidates'])}",
              flush=True)
    write(args.out / "source-receipt.json", dict(panel_sha256=PANEL_SHA, cache_receipt_sha256=CACHE_SHA,
                                               archive_receipt_sha256=SOURCE_SHA, code_sha256=code_hashes(),
                                               cached_model_sha256=cache["model_sha256"],
                                               cached_preprocessing=cache["preprocessing"], phase_label_access=False,
                                               oracle_anchor=True, budgets=BUDGETS, device="CPU", prefix=args.prefix,
                                               frames=frames, seconds=perf_counter() - start))


def compare_source(frozen, grade):
    observed = [row["offset"] for row in grade["arms"]["archived_chart_observed"] if row.get("archived")]
    missing = {tuple(row["offset"]): row for row in grade["arms"]["exact_unit_quad"]
               if row["status"] == "valid" and row["offset"] not in observed}
    if (observed != frozen["archived_offsets"]
            or set(missing) != {tuple(row["offset"]) for row in frozen["candidates"]}):
        raise ValueError(f"Archived mask or valid offset roster changed: {grade['id']}")
    eligible = {tuple(row["offset"]) for row in frozen["candidates"] if row["status"] == "eligible"}
    for row in frozen["candidates"]:
        graded = missing[tuple(row["offset"])]
        if row["quad"] != graded["quad"] or row["rgb_score"] != graded["rgb_score"]:
            raise ValueError(f"Exact projection or seam score changed: {grade['id']} {row['offset']}")
    for arm in ARMS:
        ranking = frozen["ranking"][arm]
        if len(ranking) != len(eligible) or set(map(tuple, ranking)) != eligible:
            raise ValueError(f"Unequal candidate sets: {grade['id']} {arm}")
    return missing


def classify(proposals, novel_owners, preserved_owners):
    stats = Counter(emitted=len(proposals), qualified=0, novel_qualified=0, false=0)
    qualified_faces = set()
    for row in proposals:
        if row.get("unique_qualified"):
            stats["qualified"] += 1
            fid = row["matched_face"]
            qualified_faces.add(fid)
            stats["novel_qualified"] += fid in novel_owners
        else:
            stats["false"] += 1
            stats["false/" + row["center_class"]] += 1
    stats["distinct_qualified_owners"] = len(qualified_faces)
    stats["distinct_owners_absent_from_preserved_proposals"] = len(qualified_faces - preserved_owners)
    stats["distinct_novel_owners"] = len(qualified_faces & novel_owners)
    return stats


def average_precision(proposals, novel_owners, novel_only):
    hits = [row.get("unique_qualified", False) and (not novel_only or row["matched_face"] in novel_owners)
            for row in proposals]
    if not any(hits):
        return None
    return float(np.sum((np.cumsum(hits) / np.arange(1, len(hits) + 1))[hits]) / sum(hits))


def grade_phase(args):
    start = perf_counter()
    receipt_path = args.out / "source-receipt.json"
    receipt = read(receipt_path)
    if receipt["phase_label_access"] or receipt["code_sha256"] != code_hashes():
        raise ValueError("Expected frozen score artifact and the same verifier version")
    grades = {row["id"]: row for row in read(check(args.oracle / "grades.json", GRADES_SHA))}
    eligibility, universe, common_universe, preserved = Counter(), Counter(), Counter(), Counter()
    budgets = {arm: {k: Counter() for k in BUDGETS} for arm in ARMS}
    ap = {arm: {False: [], True: []} for arm in ARMS}
    by_frame = []
    for entry in receipt["frames"]:
        name = entry["id"]
        grade = grades[name]
        if entry["availability"] == "no_oracle_anchor":
            if grade["availability"] == "eligible":
                raise ValueError(f"Missing previously scored oracle anchor: {name}")
            eligibility["frames_without_oracle_anchor"] += 1
            continue
        frozen = read(check(args.out / "source" / f"{name}.json", entry["artifact_sha256"]))
        missing = compare_source(frozen, grade)
        novel = {target["face"] for target in grade["targets"] if not target["archived_owner"]}
        observed = [row for row in grade["arms"]["archived_chart_observed"] if row["status"] == "valid"]
        preserved_owners = {row["matched_face"] for row in observed if row.get("unique_qualified")}
        preserved.update(classify(observed, novel, preserved_owners))
        universe.update(classify(list(missing.values()), novel, preserved_owners))
        common = [missing[tuple(offset)] for offset in frozen["ranking"]["rgb_geometry"]]
        common_universe.update(classify(common, novel, preserved_owners))
        eligibility["frames_with_oracle_anchor"] += 1
        eligibility["archived_offsets_within_radius"] += len(frozen["archived_offsets"])
        reference = frozen["reference"]
        eligibility["frames_with_witness_secants"] += bool(reference and reference["secants"])
        eligibility.update(row["status"] for row in frozen["candidates"])
        frame_row = dict(id=name, family=grade["family"], layout=grade["layout"], arms={})
        for arm, offsets in frozen["ranking"].items():
            ranked = [missing[tuple(offset)] for offset in offsets]
            frame_row["arms"][arm] = {}
            for k in BUDGETS:
                selected = ranked[:k]
                counts = classify(selected, novel, preserved_owners)
                counts["unused_slots"] = k - len(selected)
                counts["frames_with_emissions"] = bool(selected)
                budgets[arm][k].update(counts)
                frame_row["arms"][arm][k] = dict(counts=counts, offsets=offsets[:k])
            for novel_only, scores in ap[arm].items():
                value = average_precision(ranked, novel, novel_only)
                if value is not None:
                    scores.append(value)
        by_frame.append(frame_row)
    write(args.out / "grades.json", by_frame)
    write(args.out / "summary.json", dict(
        source_receipt_sha256=digest(receipt_path), cached_oracle_grades_sha256=GRADES_SHA,
        panel_sha256=PANEL_SHA, intended_frames=len(receipt["frames"]), eligibility=eligibility,
        all_missing_valid=universe, common_eligible_missing=common_universe, preserved_valid_observed=preserved,
        fixed_budgets=budgets, matched_eligible_macro_average_precision={
            arm: {name: dict(value=float(np.mean(ap[arm][key])) if ap[arm][key] else None,
                             positive_frames=len(ap[arm][key]))
                  for key, name in ((False, "qualified"), (True, "novel_qualified"))} for arm in ARMS},
        seconds=perf_counter() - start))


def code_hashes():
    return {name: digest(Path(__file__).with_name(name)) for name in ("verify_neighbors.py", "proposals.py", "run.py")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("source", "grade"))
    for name in ("out", "oracle"):
        parser.add_argument("--" + name, required=True, type=Path)
    for name in ("dataset", "panel", "material", "charts"):
        parser.add_argument("--" + name, type=Path)
    parser.add_argument("--prefix", type=int)
    args = parser.parse_args()
    if args.phase == "source":
        if any(getattr(args, name) is None for name in ("dataset", "panel", "material")):
            parser.error("source requires --dataset, --panel and --material")
        source_phase(args, read(check(args.panel, PANEL_SHA)))
    else:
        grade_phase(args)


if __name__ == "__main__":
    main()
