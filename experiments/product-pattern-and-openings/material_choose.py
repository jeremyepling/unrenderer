"""Fit and replay a guarded choice between archived chart IDs and factorized crop IDs."""

import argparse
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path

import numpy as np

from material_grade import record_counts
from material_track import OUT, PRODUCT_PANEL_SHA, check, read, write
from material_transfer_inputs import FIT

from evaluation.camera_relative_pilot import TRAIN_SHA256
from evaluation.training_report import trace
from training.dataset import digest, frame


CHART_METHODS = ("connected-source-atlas", "independent-texture-fold", "local-atlas-window",
                 "local-texture-anchors", "counter-scale-atlas", "multiscale-atlas")
FEATURES = (*CHART_METHODS, "archive_confidence", "archived_fallback", "chart_luma_std",
            "chart_log_side", "learned_winner_confidence", "archived_in_combo_rank",
            "archived_in_spatial_rgb_rank", "combo_relative_margin", "pattern_agrees_combo",
            "pattern_agrees_archive", "learned_agrees_combo", "learned_agrees_archive",
            "legacy_agrees_combo", "legacy_agrees_archive")
L2 = .25
MIN_POSITIVE_FAMILIES = 2
METHODS = ("archive", "combo", "by_method", "logistic")
MODEL = OUT.with_name("material-chooser") / "model.json"


def inverse_rank(options, name):
    return 1 / (1 + options.index(name)) if name in options else 0.


def source_options(run, source, row):
    name = row["id"]
    path = Path(source["paths"]["charts"]) / name / "charts.json"
    check(path, row["chart_sha256"])
    chart_rows = read(path)["charts"]
    methods = {chart["id"]: chart["method"] for chart in chart_rows}
    cells = {(chart["id"], cell["u"], cell["v"]): cell
             for chart in chart_rows for cell in chart["cells"]}
    path = run / "source" / f"{name}.json.gz"
    check(path, row["source_rankings_sha256"])
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        for line in stream:
            record = json.loads(line)
            learned = record["learned"][0]
            legacy = record["legacy"]["rgb_closed"][0]
            base = dict(xyz=record["xyz"], evidence_xy=record["evidence_xy"], learned=learned, legacy=legacy)
            chart = record.get("chart")
            if chart is None:
                yield base
                continue
            chart_id = chart["id"]
            cell = cells[chart_id, *chart["uv"]]
            arc = cell.get("block_id") or learned
            if ":" not in arc:
                arc = "minecraft:" + arc
            method = methods[chart_id]
            arms = chart["full"]["matches"]["closed"]
            combo = arms["pattern_then_chroma"]
            selected = combo["top"][0]
            pattern = arms["pattern"]["top"][0]
            rgb = arms["rgb_common"]["top"]
            cost = combo["cost"]
            margin = (cost[1] - cost[0]) / max(cost[0] + cost[1], 1e-8) if len(cost) >= 2 else 0.
            vector = [float(method == member) for member in CHART_METHODS]
            vector.extend((min(max(float(cell.get("confidence", 0)), 0), 1), float(cell.get("fallback", False)),
                           chart["full"]["luma_std"], np.log(chart["min_side"]), record["material_score"],
                           inverse_rank(combo["top"], arc), inverse_rank(rgb, arc), margin,
                           float(pattern == selected), float(pattern == arc), float(learned == selected),
                           float(learned == arc), float(legacy == selected), float(legacy == arc)))
            yield {**base, "archive": arc, "combo": selected, "method": method, "features": vector}


def logistic(features, targets, families):
    by_family = Counter(families)
    weights = np.array([1 / by_family[family] for family in families], dtype=np.float64)
    weights /= weights.sum()
    mean = np.average(features, axis=0, weights=weights)
    spread = np.maximum(np.sqrt(np.average((features - mean)**2, axis=0, weights=weights)), .10)
    inputs = np.column_stack((np.ones(len(features)), (features - mean) / spread))
    penalty = L2 * np.eye(inputs.shape[1])
    penalty[0, 0] = 1e-3
    coeff = np.zeros(inputs.shape[1])
    for _ in range(30):
        probability = 1 / (1 + np.exp(-np.clip(inputs @ coeff, -40, 40)))
        error = (probability - targets) * weights
        grad = inputs.T @ error + penalty @ coeff
        hessian = inputs.T @ ((weights * probability * (1 - probability))[:, None] * inputs) + penalty
        change = np.linalg.solve(hessian, grad)
        coeff -= change
        if np.max(abs(change)) < 1e-8:
            break
    return dict(mean=mean.tolist(), scale=spread.tolist(), weights=coeff.tolist())


def fitted_rules(samples):
    if sum(item["combo_correct"] for item in samples) in (0, len(samples)):
        raise ValueError("Chooser fit must include both decisive outcomes")
    features = np.asarray([row["features"] for row in samples])
    outcome = np.array([row["combo_correct"] for row in samples])
    families = [row["family"] for row in samples]
    method_effect = defaultdict(Counter)
    for row in samples:
        method_effect[row["method"]][row["family"]] += 1 if row["combo_correct"] else -1
    simple = sorted(method for method, effects in method_effect.items()
                    if sum(effects.values()) > 0 and sum(value > 0 for value in effects.values()) >= MIN_POSITIVE_FAMILIES)
    return dict(method_gate=simple, per_method_fit_effect=dict(method_effect),
                logistic=logistic(features, outcome, families), training_decisive=len(samples),
                training_families=len(set(families)), decisive_combo=sum(outcome).item())


def decisions(recipe, row):
    if row["combo"] == row["archive"]:
        return {method: row[method] if method in row else row["archive"] for method in METHODS}
    fit = recipe["logistic"]
    standardized = (np.asarray(row["features"]) - fit["mean"]) / fit["scale"]
    values = np.asarray(fit["weights"])
    choose_combo = values[0] + values[1:] @ standardized > 0
    return dict(combo=row["combo"], archive=row["archive"],
                by_method=row["combo"] if row["method"] in recipe["method_gate"] else row["archive"],
                logistic=row["combo"] if choose_combo else row["archive"])


def training_examples(args, source):
    check(args.fit_manifest, TRAIN_SHA256)
    fit_families = {row["family"] for row in read(args.fit_manifest)["frames"]}
    panel = Path(source["paths"]["panel"])
    check(panel, PRODUCT_PANEL_SHA)
    full_entries = read(panel)["frames"]
    eligible = [row for row in full_entries if row["family"] in fit_families]
    if len(eligible) != 25:
        raise ValueError("Chooser must fit on the prescribed 25 overlapping development views")
    score_path = args.run / "scores.json"
    grades = read(score_path)
    check(args.run / "source-receipt.json", grades["source_receipt_sha256"])
    score_by_id = {row["id"]: row for row in grades["frames"] if row["fit_family_overlap"]}
    if score_by_id.keys() != {row["id"] for row in eligible}:
        raise ValueError("Fit manifest and recorded cohort overlap disagree")
    source_by_id = {row["id"]: row for row in source["frames"]}
    samples = []
    totals = Counter()
    for frame_row in eligible:
        name = frame_row["id"]
        frozen = source_by_id[name]
        choices = source_options(args.run, source, frozen)
        build_path = Path(source["paths"]["builds"]) / f"{name}.json"
        check(build_path, frozen["adjacency_build_sha256"])
        _, owners, visible = frame(Path(source["paths"]["root"]), frame_row, frame_row["split"])
        traced = trace(read(build_path), owners, visible, score_by_id[name]["registration"])
        truth = {tuple(block["xyz_world"]): block["block_id"] for block in visible.values()}
        for (point, (own, _)), row in zip(traced.items(), choices, strict=True):
            if not own or "combo" not in row:
                continue
            totals["exact_own_chart"] += 1
            arc_ok = truth[point] == row["archive"]
            combo_ok = truth[point] == row["combo"]
            totals["both_correct" if arc_ok and combo_ok else "both_wrong" if not arc_ok and not combo_ok else "decisive"] += 1
            if arc_ok != combo_ok:
                samples.append(dict(**row, family=frame_row["family"], true=truth[point], combo_correct=combo_ok))
    return samples, eligible, totals, digest(score_path)


def fit(args, source):
    samples, eligible, totals, scoring_hash = training_examples(args, source)
    recipe = fitted_rules(samples)
    folds = {}
    for family in sorted({row["family"] for row in samples}):
        fit_rows = [row for row in samples if row["family"] != family]
        hold = [row for row in samples if row["family"] == family]
        loo = fitted_rules(fit_rows)
        counts = Counter()
        for row in hold:
            true = row["true"]
            arms = {arm: [chosen] for arm, chosen in decisions(loo, row).items()}
            record_counts(counts, true, arms, "archive")
        folds[family] = counts
    family_cv = Counter()
    for values in folds.values():
        family_cv.update(values)
    args.model.parent.mkdir(parents=True, exist_ok=True)
    if args.model.exists():
        raise ValueError("Use a new chooser model output")
    write(args.model, dict(
        **recipe, code_sha256=digest(Path(__file__)), source_sha256=digest(args.run / "source-receipt.json"),
        score_sha256=scoring_hash, fit_manifest_sha256=TRAIN_SHA256,
        features=FEATURES, l2=L2, training_counts=totals, fit_views=[row["id"] for row in eligible],
        fit_families=sorted({row["family"] for row in eligible}), simple_min_positive_families=MIN_POSITIVE_FAMILIES,
        leave_one_family_out=family_cv, leave_one_family_out_by_family=folds,
        training_policy="Only decisive photographed rows from the fixed 25 previously fitted family views. Equal total logistic weight per family. Keep archived on uncertain or exact equality."))


def predict(args, source):
    recipe = read(args.model)
    if recipe["features"] != list(FEATURES) or recipe["fit_manifest_sha256"] != TRAIN_SHA256:
        raise ValueError("Unexpected chooser fit provenance")
    args.out.mkdir(parents=True, exist_ok=False)
    rows = []
    for frame_row in source["frames"]:
        name = frame_row["id"]
        path = args.out / f"{name}.json.gz"
        with gzip.open(path, "wt", encoding="utf-8", newline="\n", compresslevel=3) as stream:
            for row in source_options(args.run, source, frame_row):
                chart = "combo" in row
                result = decisions(recipe, row) if chart else None
                stream.write(json.dumps(dict(xyz=row["xyz"], evidence_xy=row["evidence_xy"],
                    learned=row["learned"], legacy=row["legacy"], chart=result), separators=(",", ":")) + "\n")
        rows.append(dict(id=name, predictions_sha256=digest(path), outputs=frame_row["outputs"]))
    write(args.out / "source-receipt.json", dict(label_access=False, complete=True, frames=rows,
          scores_used=False, model_sha256=digest(args.model),
          candidate_source_sha256=digest(args.run / "source-receipt.json"), code_sha256=digest(Path(__file__))))


def grade_frame(args, entry, source, hashes, predicted, registration):
    name = entry["id"]
    path = args.out / f"{name}.json.gz"
    check(path, predicted["predictions_sha256"])
    _, owners, visible = frame(Path(source["paths"]["root"]), entry, entry["split"])
    build_path = Path(source["paths"]["builds"]) / f"{name}.json"
    check(build_path, hashes["adjacency_build_sha256"])
    traced = trace(read(build_path), owners, visible, registration)
    truth = {tuple(block["xyz_world"]): block["block_id"] for block in visible.values()}
    scopes = defaultdict(Counter)
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        for (point, (own, _)), row in zip(traced.items(), map(json.loads, stream), strict=True):
            expected = truth.get(point)
            if expected is None:
                continue
            chart = row["chart"]
            if chart:
                values = {key: [name] for key, name in chart.items()}
                for section in (["chart_coordinate", "chart_owned"] if own else ["chart_coordinate"]):
                    record_counts(scopes[section], expected, values, "archive")
            for fallback in ("learned", "legacy"):
                arms = {key: [name] for key, name in (chart or dict.fromkeys(METHODS, row[fallback])).items()}
                scopes[fallback + "/coordinate"]["reference_fallback_exact"] += expected == row[fallback]
                record_counts(scopes[fallback + "/coordinate"], expected, arms, "archive")
                if own:
                    scopes[fallback + "/owned"]["reference_fallback_exact"] += expected == row[fallback]
                    record_counts(scopes[fallback + "/owned"], expected, arms, "archive")
    return scopes


def grade(args, source):
    receipt_path = args.out / "source-receipt.json"
    receipt = read(receipt_path)
    if not receipt["complete"] or receipt["label_access"]:
        raise ValueError("Freeze all chooser predictions before scoring")
    check(args.run / "source-receipt.json", receipt["candidate_source_sha256"])
    check(args.model, receipt["model_sha256"])
    score_path = args.run / "scores.json"
    baseline = read(score_path)
    check(args.run / "source-receipt.json", baseline["source_receipt_sha256"])
    refs = {key: {row["id"]: row for row in rows} for key, rows in (
        ("prediction", receipt["frames"]), ("source", source["frames"]), ("score", baseline["frames"]))}
    panel = Path(source["paths"]["panel"])
    check(panel, source["panel_sha256"])
    aggregates = defaultdict(lambda: defaultdict(Counter))
    frames = []
    for entry in read(panel)["frames"]:
        name = entry["id"]
        prior = refs["score"][name]
        scopes = grade_frame(args, entry, source, refs["source"][name], refs["prediction"][name], prior["registration"])
        for section, counts in scopes.items():
            aggregates["all"][section].update(counts)
            group = "fit_seen" if prior["fit_family_overlap"] else "fit_disjoint"
            aggregates[group][section].update(counts)
        frames.append(dict(id=name, placement=prior["placement"], scopes=scopes))
    write(args.out / "scores.json", dict(frozen_predictions_sha256=digest(receipt_path),
          frozen_scores_sha256=digest(score_path), groups=aggregates, frames=frames))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("fit", "predict", "grade"))
    parser.add_argument("--run", type=Path, default=OUT)
    parser.add_argument("--out", type=Path, default=MODEL.parent / "product")
    parser.add_argument("--model", type=Path, default=MODEL)
    parser.add_argument("--fit-manifest", type=Path, default=FIT)
    args = parser.parse_args()
    source = read(args.run / "source-receipt.json")
    if not source["complete"] or source["label_access"] or source["smoke_prefix"] is not None:
        raise ValueError("Expected a complete source-only chart material input")
    {"fit": fit, "predict": predict, "grade": grade}[args.action](args, source)


if __name__ == "__main__":
    main()
