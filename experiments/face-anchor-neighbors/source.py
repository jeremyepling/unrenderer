"""Test finite local rulers at saved RGB crop sites, with separate source and grading phases."""

import argparse
from collections import Counter, defaultdict
from itertools import product
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image

from measure import compare_corners, is_complete, raster
from proposals import UNIT, area, homography, project, translate, valid_quad
from run import PANEL_SHA, SOURCE_SHA, archive, check, read, write
from training.dataset import digest, frame


SEED_LIMIT = 12
HELD_OUT_LIMIT = 6
WITNESS_RADIUS = 6
MIN_WITNESS_SIDE = 8
MIN_PAIRS = 2
MIN_AXIS_CORRELATION = .60
MIN_MARGIN = .04
MIN_CONTRAST = 3.
IDENTITY = "original"
VARIANTS = {IDENTITY: (1., 0.), "half": (.5, 0.), "double": (2., 0.),
            "quadruple": (4., 0.), "phase_plus": (1., .2), "phase_minus": (1., -.2)}
POSITIONS = np.array(list(product(range(-WITNESS_RADIUS, WITNESS_RADIUS + 1), repeat=2)))
TEXELS = np.array(list(product(np.linspace(.09, .91, 8), repeat=2)))


def at_centered_scale(matrix, scale, phase):
    local = translate([.5 + phase, .5 - phase]) @ np.diag([scale, scale, 1.]) @ translate([-.5, -.5])
    return matrix @ local


def finite_quad(matrix, cell):
    points = UNIT + cell
    w = points @ matrix[2, :2] + matrix[2, 2]
    if not (w * np.sign(matrix[2] @ [.5, .5, 1.]) > 1e-8).all():
        return None
    quad = project(matrix, points)
    return quad if valid_quad(quad) else None


def native_xy(cell, size, image_size):
    return (np.asarray(cell["evidence"]) + .5) * image_size / size


def choose_seeds(cells, fields, size, image_size):
    """Shortlist one fixed source candidate per chart, without any reference data."""
    seeds_by_chart = {}
    for cell in cells:
        quad = cell["quad"]
        sides = np.linalg.norm(np.roll(quad, -1, axis=0) - quad, axis=1)
        if not valid_quad(quad) or sides.min() < MIN_WITNESS_SIDE:
            continue
        px = native_xy(cell, size, image_size)
        i, j = np.floor(px * np.array(fields.shape[::-1]) / image_size).astype(int)
        if not (0 <= i < fields.shape[1] and 0 <= j < fields.shape[0]):
            continue
        structure = max(0., float(cell["chart_confidence"])) * (area(quad) ** .5) * cell["retained"]
        candidate = dict(cell, structure=structure, near=float(fields[j, i]))
        rival = seeds_by_chart.get(cell["chart"])
        if rival is None or (structure, cell["selection_sha256"]) > (rival["structure"], rival["selection_sha256"]):
            seeds_by_chart[cell["chart"]] = candidate
    shortlist = sorted(seeds_by_chart.values(), key=lambda row: (-row["structure"], row["selection_sha256"]))[:SEED_LIMIT]
    if not shortlist:
        return {}, []
    strongest = shortlist[0]
    comparably_clear = [row for row in shortlist if row["structure"] >= .75 * strongest["structure"]]
    foreground = max(comparably_clear, key=lambda row: (row["near"], row["structure"], row["selection_sha256"]))
    return {"strongest_anywhere": strongest, "foreground_first": foreground}, shortlist


def grade_roster(cells, seed):
    origin = np.asarray(seed["uv"])
    chart_cells = [row for row in cells if row["chart"] == seed["chart"]]
    held_out = sorted((row for row in chart_cells if 2 <= np.max(np.abs(np.asarray(row["uv"]) - origin)) <= 3),
                      key=lambda row: row["selection_sha256"])[:HELD_OUT_LIMIT]
    return [seed] + held_out, chart_cells


def get_crops(variants, roster, size, image_size):
    crops = {}
    for variant, matrix in variants.items():
        inverse = np.linalg.inv(matrix)
        rows = []
        for index, row in enumerate(roster):
            evidence = native_xy(row, size, image_size)
            cell = project(inverse, evidence)
            if variant == IDENTITY:
                crop = row["quad"]
            elif index == 0:
                crop = finite_quad(matrix, [0, 0])
            elif np.isfinite(cell).all() and (np.abs(cell) < 250).all():
                crop = finite_quad(matrix, np.floor(cell))
            else:
                crop = None
            rows.append(dict(evidence=[int(i) for i in np.floor(evidence)], uv=row["uv"],
                             quad=crop.tolist() if crop is not None else None))
        crops[variant] = rows
    return crops


def exclusion_mask(xy, quads):
    excluded = np.zeros(xy.shape[:-1], dtype=bool)
    for quad in quads:
        if quad is None:
            continue
        matrix = homography(np.asarray(quad), UNIT)
        cell = project(matrix, xy)
        excluded |= ((cell >= 0) & (cell <= 1)).all(axis=-1)
    return excluded


def witness_signatures(gray, matrix, original, observed_cells, excluded_quads):
    """Use only chart-supported tiles and exclude all offered evaluation footprints."""
    height, width = gray.shape
    xy = project(matrix, POSITIONS[:, None, :] + TEXELS)
    field = np.isfinite(xy).all(axis=-1) & (xy >= 0).all(axis=-1) & (xy < [width, height]).all(axis=-1)
    pixels = np.floor(np.where(field[..., None], xy, 0)).astype(int)
    centers = pixels + .5
    clear = ~exclusion_mask(centers, excluded_quads) & field
    original_cell = project(np.linalg.inv(original), centers)
    safe = np.isfinite(original_cell).all(axis=-1) & (np.abs(original_cell) < 250).all(axis=-1)
    origin_uv = np.floor(np.where(safe[..., None], original_cell, 0)).astype(int)
    chart = np.zeros(clear.shape, dtype=bool)
    for u, v in observed_cells:
        chart |= (origin_uv[..., 0] == u) & (origin_uv[..., 1] == v)
    valid = (clear & safe & chart).all(axis=-1)
    signatures = {}
    for index in np.flatnonzero(valid):
        offset = POSITIONS[index]
        if not (quad := finite_quad(matrix, offset)) is None:
            sides = np.linalg.norm(np.roll(quad, -1, axis=0) - quad, axis=1)
            if sides.min() < MIN_WITNESS_SIDE:
                continue
            x, y = pixels[index].T
            values = gray[y, x].astype(float)
            if values.std() >= MIN_CONTRAST:
                centered = values - values.mean()
                signatures[tuple(offset)] = centered / np.linalg.norm(centered)
    return signatures


def witness_folds(signatures):
    """Use disjoint checkerboards, each requiring evidence in both axes."""
    folds = [[[], []] for _ in range(2)]
    for (u, v), signature in signatures.items():
        fold = (u + v) % 2
        for axis, neighbor in enumerate(((u + 2, v), (u, v + 2))):
            if neighbor in signatures:
                folds[fold][axis].append(float(signature @ signatures[neighbor]))
    return [dict(axes=[float(np.median(pair)) if len(pair) >= MIN_PAIRS else None for pair in axes],
                 pairs=[len(pair) for pair in axes]) for axes in folds]


def choose_variant(scores):
    def strength(row, fold):
        axes = row[fold]["axes"]
        return min(axes) if None not in axes else -1.

    ranked = sorted(scores, key=lambda name: (-strength(scores[name], 0), name != IDENTITY, name))
    winner = ranked[0]
    if winner == IDENTITY:
        return IDENTITY, "original_led_first_fold" if strength(scores[winner], 0) >= 0 else "insufficient_support"
    for fold in (0, 1):
        value = strength(scores[winner], fold)
        runner_up = max(strength(score, fold) for name, score in scores.items() if name != winner)
        if value < MIN_AXIS_CORRELATION or value - runner_up < MIN_MARGIN:
            return IDENTITY, "unconfirmed_or_ambiguous_repeat"
    return winner, "repeat_confirmed"


def predict_at_seed(gray, seed, cells, size, image_size):
    variants = {name: at_centered_scale(seed["matrix"], *values) for name, values in VARIANTS.items()}
    roster, chart = grade_roster(cells, seed)
    crops = get_crops(variants, roster, size, image_size)
    excluded_quads = [row["quad"] for rows in crops.values() for row in rows]
    observed_cells = [tuple(np.asarray(row["uv"]) - seed["uv"]) for row in chart]
    scores = {name: witness_folds(witness_signatures(gray, matrix, seed["matrix"], observed_cells, excluded_quads))
              for name, matrix in variants.items()}
    selected, reason = choose_variant(scores)
    return dict(chart=seed["chart"], uv=seed["uv"], structure=seed["structure"], near=seed["near"],
                chosen=selected, reason=reason, crops=crops, verifier=scores)


def source_phase(args, panel, archived):
    start = perf_counter()
    source_entries = {row["id"]: row for row in archived["frames"]}
    charts = args.charts or Path(archived["paths"]["charts"])
    builds = args.builds or Path(archived["paths"]["builds"])
    (args.out / "source").mkdir(parents=True, exist_ok=False)
    results = []
    for entry in panel["frames"][:args.prefix]:
        name = entry["id"]
        if entry["split"] not in {"train", "validation"} or name != Path(name).name:
            raise ValueError("Expected pinned nonsealed RGB ID")
        saved = source_entries[name]
        evidence_size, cells = archive(entry, saved, args.material, charts, builds)
        rgb = check(args.dataset / "frames" / name / "rgb.png", saved["rgb_sha256"])
        cached = check(charts / f"{name}.npz", saved["fields_sha256"])
        with np.load(cached, allow_pickle=False) as field:
            depth = field["depth"]
        with Image.open(rgb) as image:
            gray = np.asarray(image.convert("L"))
        image_size = np.array(gray.shape[::-1])
        seeds, shortlist = choose_seeds(cells, depth, evidence_size, image_size)
        selections = {}
        for name_of_rule, seed in seeds.items():
            counterpart = selections.get("strongest_anywhere")
            if counterpart and (counterpart["chart"], counterpart["uv"]) == (seed["chart"], seed["uv"]):
                selections[name_of_rule] = counterpart
            else:
                selections[name_of_rule] = predict_at_seed(gray, seed, cells, evidence_size, image_size)
        output = args.out / "source" / f"{name}.json"
        write(output, dict(id=name, archived_cell_count=len(cells),
                           shortlist=[{key: seed[key] for key in ("chart", "uv", "structure", "near")}
                                      for seed in shortlist], arms=selections))
        results.append(dict(id=name, artifact_sha256=digest(output), rgb_sha256=saved["rgb_sha256"],
                            cached_fields_sha256=saved["fields_sha256"]))
        print(f"source {name}: " + ", ".join(f"{key}={row['chosen']}" for key, row in selections.items()), flush=True)
    write(args.out / "source-receipt.json", dict(panel_sha256=PANEL_SHA, parent_source_sha256=SOURCE_SHA,
                                               prefix=args.prefix, label_access=False, variants=VARIANTS,
                                               code_sha256=code_hashes(), device="CPU", frames=results,
                                               seconds=perf_counter() - start))


def code_hashes():
    return {name: digest(Path(__file__).with_name(name)) for name in ("source.py", "run.py", "measure.py", "proposals.py")}


def grade_crop(crop, owners, faces, blocks):
    x, y = crop["evidence"]
    face = faces.get(int(owners[y, x]))
    if face is None:
        return dict(status="background_evidence")
    shape = blocks[face["block"]]["geometry_kind"]
    if shape != "full_cube" or not is_complete(face, 8):
        return dict(status="not_complete_full_cube", shape=shape)
    quad = np.asarray(crop["quad"]) if crop["quad"] is not None else None
    if quad is None or not valid_quad(quad):
        return dict(status="invalid_proposed_quad", shape=shape, face=face["id"])
    target = np.asarray(face["corners_px"])
    pixels = raster(owners, quad)
    count = int((pixels == face["id"]).sum())
    coverage = count / face["visible_pixels"]
    ownership = count / len(pixels) if len(pixels) else 0.
    rms = compare_corners(quad, target)
    return dict(status="measured", shape=shape, face=face["id"], ownership=ownership, visible_coverage=coverage,
                area_ratio=area(quad) / area(target), uv_rms=rms,
                qualified=coverage >= .80 and ownership >= .80 and rms is not None and rms <= .20)


def grade_phase(args, panel):
    receipt_path = args.out / "source-receipt.json"
    receipt = read(receipt_path)
    if receipt["label_access"] or receipt["panel_sha256"] != PANEL_SHA or receipt["code_sha256"] != code_hashes():
        raise ValueError("Expected frozen source pass and same scorer version")
    manifest = {row["id"]: row for row in panel["frames"]}
    rows = []
    for entry in receipt["frames"]:
        name = entry["id"]
        frozen = read(check(args.out / "source" / f"{name}.json", entry["artifact_sha256"]))
        image, owners, _ = frame(args.dataset, manifest[name], manifest[name]["split"])
        labels = read(image.with_name("labels.json"))
        faces = {row["id"]: row for row in labels["faces"]}
        blocks = {row["id"]: row for row in labels["blocks"]}
        result = dict(id=name, layout=manifest[name]["layout"], family=manifest[name]["family"], arms={})
        for arm, decision in frozen["arms"].items():
            grades = {name: [grade_crop(crop, owners, faces, blocks) for crop in crops]
                      for name, crops in decision["crops"].items()}
            result["arms"][arm] = dict(chart=decision["chart"], uv=decision["uv"], chosen=decision["chosen"],
                                       reason=decision["reason"], grades=grades)
        rows.append(result)
    write(args.out / "grades.json", rows)
    write(args.out / "summary.json", dict(source_receipt_sha256=digest(receipt_path), summary=summary(rows)))


def summary(rows):
    result = {}
    for arm in ("strongest_anywhere", "foreground_first"):
        counts = defaultdict(Counter)
        reasons = Counter()
        different = 0
        for row in rows:
            decision = row["arms"].get(arm)
            if not decision:
                reasons["no_source_seed"] += 1
                continue
            other = row["arms"]["strongest_anywhere"]
            different += (decision["chart"], decision["uv"]) != (other["chart"], other["uv"])
            reasons[decision["reason"]] += 1
            grades = decision["grades"]
            baseline, selected = grades[IDENTITY], grades[decision["chosen"]]
            for index, (before, after) in enumerate(zip(baseline, selected, strict=True)):
                variants = {name: crops[index] for name, crops in grades.items()}
                key = "seed" if index == 0 else "held_out_archived_neighbors"
                tally = counts[key]
                tally["sites"] += 1
                tally["reference/" + before["status"]] += 1
                tally["original_qualified"] += before.get("qualified", False)
                tally["selected_qualified"] += after.get("qualified", False)
                tally["best_offered_qualified"] += any(metric.get("qualified", False) for metric in variants.values())
                tally["qualified_gains"] += after.get("qualified", False) and not before.get("qualified", False)
                tally["qualified_losses"] += before.get("qualified", False) and not after.get("qualified", False)
        result[arm] = dict(anchor_selection_reasons=dict(reasons), differs_from_strongest=different,
                           outcomes={key: dict(value) for key, value in counts.items()})
    return dict(frames=len(rows), families=len({row["family"] for row in rows}), arms=result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("source", "grade"))
    for name in ("dataset", "panel", "out"):
        parser.add_argument("--" + name, required=True, type=Path)
    for name in ("material", "charts", "builds"):
        parser.add_argument("--" + name, type=Path)
    parser.add_argument("--prefix", type=int)
    args = parser.parse_args()
    panel = read(check(args.panel, PANEL_SHA))
    if args.phase == "source":
        if args.material is None:
            parser.error("--material is required for source phase")
        archived = read(check(args.material / "source-receipt.json", SOURCE_SHA))
        source_phase(args, panel, archived)
    else:
        grade_phase(args, panel)


if __name__ == "__main__":
    main()
