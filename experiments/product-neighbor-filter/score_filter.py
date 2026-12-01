"""Score frozen product-neighbor selectors at the saved wide-multiplier shift."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys
from time import perf_counter

from evaluation.depth_prior_pilot import fixed_score
from evaluation.pretrained_lattice_phase import located_sets
from evaluation.training_report import summarize
from training.dataset import digest, frame


ARMS = ("confidence", "support", "adjacency", "local_face")
COHORT = Path(r"C:\code\minecraft\unrenderer\runs\product-panel-36\cohort.json")
BASE_RUN = Path(r"C:\code\minecraft\unrenderer\runs\product-camera-texture-36")
DATA_ROOT = Path(r"D:\MinecraftDatasets\visible-block-training-v1")
FIT = Path(r"C:\code\minecraft\unrenderer-worktrees\specialist-evidence\datasets\camera-relative\train.json")


def adjacent_pairs(blocks):
    """Undirected six-neighbor coordinate pairs in an unregistered build."""
    points = {tuple(block["xyz"]) for block in blocks}
    return adjacent_point_pairs(points)


def adjacent_point_pairs(points):
    """Undirected six-neighbor coordinate pairs for XYZ positions."""
    points = {tuple(point) for point in points}
    pairs = set()
    for x, y, z in points:
        for neighbor in ((x + 1, y, z), (x, y + 1, z), (x, y, z + 1)):
            if neighbor in points:
                pairs.add(((x, y, z), neighbor))
    return pairs


def pooled(rows):
    counts = {key: sum(row[key] for row in rows)
              for key in ("correct", "correct_id", "own", "own_id", "missing", "extras", "outputs")}
    counts["visible"] = counts["correct"] + counts["missing"]
    denominator = counts["visible"] + counts["outputs"]
    counts["placement_f1"] = 2 * counts["correct"] / denominator if denominator else 1.0
    counts["typed_f1"] = 2 * counts["correct_id"] / denominator if denominator else 1.0
    counts["own_exact_rate"] = counts["own"] / counts["visible"] if counts["visible"] else 1.0
    counts["own_typed_rate"] = counts["own_id"] / counts["visible"] if counts["visible"] else 1.0
    counts["adjacent_pairs"] = sum(row["adjacent_pairs"] for row in rows)
    counts["baseline_adjacent_pairs"] = sum(row["baseline_adjacent_pairs"] for row in rows)
    counts["adjacent_pair_retention"] = (
        sum(row["adjacent_kept"] for row in rows) / counts["baseline_adjacent_pairs"]
        if counts["baseline_adjacent_pairs"] else 1.0)
    counts["lost_correct"] = sum(row["lost_correct"] for row in rows)
    counts["lost_correct_id"] = sum(row["lost_correct_id"] for row in rows)
    counts["lost_own"] = sum(row["lost_own"] for row in rows)
    counts["lost_own_id"] = sum(row["lost_own_id"] for row in rows)
    counts["lost_correct_fraction"] = (
        counts["lost_correct"] / sum(row["baseline_correct"] for row in rows)
        if sum(row["baseline_correct"] for row in rows) else 0.0)
    counts["lost_own_id_fraction"] = (
        counts["lost_own_id"] / sum(row["baseline_own_id"] for row in rows)
        if sum(row["baseline_own_id"] for row in rows) else 0.0)
    counts["reference_adjacent_pairs"] = sum(row["reference_adjacent_pairs"] for row in rows)
    counts["reference_matched_adjacency"] = sum(row["reference_matched_adjacency"] for row in rows)
    counts["reference_adjacency_recall"] = (
        counts["reference_matched_adjacency"] / counts["reference_adjacent_pairs"]
        if counts["reference_adjacent_pairs"] else 1.0)
    counts["lost_reference_matched_adjacency"] = sum(row["lost_reference_matched_adjacency"] for row in rows)
    return counts


def random_thinning_expectation(rows):
    """Expected fixed-shift counts if each frame uniformly keeps k of N blocks."""
    result = {key: 0.0 for key in ("correct", "correct_id", "own", "own_id", "missing", "extras", "outputs",
                                    "adjacent_pairs")}
    for row in rows:
        n = row["baseline_outputs"]
        k = row["budget"]
        probability = k / n if n else 0.0
        edge_probability = k * (k - 1) / (n * (n - 1)) if n > 1 else 0.0
        result["correct"] += row["baseline_correct"] * probability
        result["correct_id"] += row["baseline_correct_id"] * probability
        result["own"] += row["baseline_own"] * probability
        result["own_id"] += row["baseline_own_id"] * probability
        result["missing"] += row["visible"] - row["baseline_correct"] * probability
        result["extras"] += (n - row["baseline_correct"]) * probability
        result["outputs"] += k
        result["adjacent_pairs"] += row["baseline_adjacent_pairs"] * edge_probability
        result["reference_matched_adjacency"] = result.get("reference_matched_adjacency", 0.0) + row["baseline_reference_matched_adjacency"] * edge_probability
        result["reference_adjacent_pairs"] = result.get("reference_adjacent_pairs", 0.0) + row["reference_adjacent_pairs"]
    result["visible"] = sum(row["visible"] for row in rows)
    denominator = result["visible"] + result["outputs"]
    result["placement_f1"] = 2 * result["correct"] / denominator if denominator else 1.0
    result["typed_f1"] = 2 * result["correct_id"] / denominator if denominator else 1.0
    result["reference_adjacency_recall"] = (
        result["reference_matched_adjacency"] / result["reference_adjacent_pairs"]
        if result["reference_adjacent_pairs"] else 1.0)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DATA_ROOT)
    parser.add_argument("--out", type=Path, default=Path(
        r"C:\code\minecraft\unrenderer\runs\product-neighbor-filter-36"))
    args = parser.parse_args()
    started = perf_counter()
    cohort = json.loads(COHORT.read_text(encoding="utf-8"))
    baseline_receipt_path = BASE_RUN / "scores.json"
    baseline_receipt = json.loads(baseline_receipt_path.read_text(encoding="utf-8"))
    source_receipt_path = args.out / "source-receipt.json"
    source_receipt = json.loads(source_receipt_path.read_text(encoding="utf-8"))
    if (not source_receipt.get("complete") or source_receipt.get("expected_frames") != len(cohort["frames"])
            or source_receipt.get("smoke_prefix") is not None):
        raise ValueError("Expected a complete full-cohort selector receipt, not a smoke prefix")
    cohort_ids = [row["id"] for row in cohort["frames"]]
    base_rows = {row["id"]: row for row in baseline_receipt["frames"]}
    source_rows = {row["id"]: row for row in source_receipt["frames"]}
    if set(base_rows) != set(cohort_ids) or set(source_rows) != set(cohort_ids):
        raise ValueError("Baseline, selector receipt, and frozen cohort must contain the exact same IDs")
    if set(source_receipt["arms"]) != set(ARMS):
        raise ValueError("Unexpected selector arms")
    fit = json.loads(FIT.read_text(encoding="utf-8"))
    fit_families = {row["family"] for row in fit["frames"]}
    rows = []
    for cohort_row in cohort["frames"]:
        name = cohort_row["id"]
        base_row = base_rows[name]
        source_row = source_rows[name]
        split = cohort_row["split"]
        entry = dict(base_row)
        if entry["split"] != split or entry["family"] != cohort_row["family"]:
            raise ValueError(f"Baseline provenance mismatch for {name}")
        base_path = BASE_RUN / "builds" / "wide_multiplier" / f"{name}.json"
        base_build = json.loads(base_path.read_text(encoding="utf-8"))
        if digest(base_path) != source_row["saved_build_sha256"]:
            raise ValueError(f"Frozen baseline build hash mismatch for {name}")
        if not source_row.get("hash_match") or source_row["replayed_build_sha256"] != source_row["saved_build_sha256"]:
            raise ValueError(f"Source replay did not match saved baseline for {name}")
        if len(base_build["blocks"]) != source_row["natural_count"]:
            raise ValueError(f"Natural count mismatch for {name}")
        expected_budget = (4 * len(base_build["blocks"]) + 4) // 5
        if source_row["budget"] != expected_budget:
            raise ValueError(f"Expected ceil(80% of natural outputs) budget on {name}")

        rgb, owners, visible = frame(args.root, entry, split)
        truth = {tuple(block["xyz_world"]): block["block_id"] for block in visible.values()}
        shift = tuple(base_row["scores"]["ordinary"]["wide_multiplier"]["registration"])
        baseline_score = fixed_score(entry, base_build, owners, visible, truth, shift)
        baseline_sets = located_sets(base_build, owners, visible, truth, shift)
        natural_pairs = adjacent_pairs(base_build["blocks"])
        if source_row.get("natural_adjacent_pairs") != len(natural_pairs):
            raise ValueError(f"Natural adjacency count mismatch for {name}")
        reference_pairs = adjacent_point_pairs(truth)
        baseline_matched_adjacency = {
            (tuple(a[k] + shift[k] for k in range(3)), tuple(b[k] + shift[k] for k in range(3)))
            for a, b in natural_pairs
            if tuple(a[k] + shift[k] for k in range(3)) in truth
            and tuple(b[k] + shift[k] for k in range(3)) in truth
        }
        frame_row = dict(id=name, family=entry["family"], layout=cohort_row["layout"], split=split,
                         fit_family_overlap=entry["family"] in fit_families,
                         registration=shift, visible=len(truth), baseline_outputs=len(base_build["blocks"]),
                         budget=expected_budget,
                         baseline_adjacent_pairs=len(natural_pairs), baseline_correct=baseline_score["correct"],
                         baseline_correct_id=baseline_score["correct_id"], baseline_own=baseline_score["own"],
                         baseline_own_id=baseline_score["own_id"], reference_adjacent_pairs=len(reference_pairs),
                         baseline_reference_matched_adjacency=len(baseline_matched_adjacency), selectors={})
        for arm in ARMS:
            arm_receipt = source_row["arms"][arm]
            filtered_path = args.out / arm / f"{name}.json"
            build = json.loads(filtered_path.read_text(encoding="utf-8"))
            if digest(filtered_path) != arm_receipt["sha256"]:
                raise ValueError(f"Selector build hash mismatch for {arm}/{name}")
            if len(build["blocks"]) != source_row["budget"] or arm_receipt["output_count"] != len(build["blocks"]):
                raise ValueError(f"Output count differs from frozen budget for {arm}/{name}")
            original_by_xyz = {tuple(block["xyz"]): block for block in base_build["blocks"]}
            selected_by_xyz = {tuple(block["xyz"]): block for block in build["blocks"]}
            if len(selected_by_xyz) != len(build["blocks"]):
                raise ValueError(f"Duplicate coordinates in selected output for {arm}/{name}")
            if not set(selected_by_xyz) < set(original_by_xyz):
                raise ValueError(f"Selected output must be a strict coordinate subset for {arm}/{name}")
            if any(original_by_xyz[p] != block for p, block in selected_by_xyz.items()):
                raise ValueError(f"Selector changed block metadata for {arm}/{name}")
            if arm_receipt["removed_count"] != len(base_build["blocks"]) - len(build["blocks"]):
                raise ValueError(f"Removal count mismatch for {arm}/{name}")

            metrics = fixed_score(entry, build, owners, visible, truth, shift)
            selected_sets = located_sets(build, owners, visible, truth, shift)
            adjacency = adjacent_pairs(build["blocks"])
            if arm_receipt["adjacent_pairs"] != len(adjacency):
                raise ValueError(f"Grid-6 adjacency count differs from receipt for {arm}/{name}")
            matched_adjacency = {
                (tuple(a[k] + shift[k] for k in range(3)), tuple(b[k] + shift[k] for k in range(3)))
                for a, b in adjacency
                if tuple(a[k] + shift[k] for k in range(3)) in truth
                and tuple(b[k] + shift[k] for k in range(3)) in truth
            }
            metrics.update(outputs=len(build["blocks"]), adjacent_pairs=len(adjacency),
                           adjacent_pairs_receipt=arm_receipt["adjacent_pairs"],
                           lost_correct=len(baseline_sets["correct"] - selected_sets["correct"]),
                           lost_correct_id=len(baseline_sets["correct_id"] - selected_sets["correct_id"]),
                           lost_own=len(baseline_sets["own"] - selected_sets["own"]),
                           lost_own_id=len(baseline_sets["own_id"] - selected_sets["own_id"]),
                           correct_retention=(len(selected_sets["correct"]) / len(baseline_sets["correct"])
                                             if baseline_sets["correct"] else 1.0),
                           own_id_retention=(len(selected_sets["own_id"]) / len(baseline_sets["own_id"])
                                             if baseline_sets["own_id"] else 1.0),
                           adjacency_kept=len(natural_pairs & adjacency),
                           adjacency_lost=len(natural_pairs - adjacency),
                           adjacency_new=len(adjacency - natural_pairs),
                           adjacency_retention=(len(natural_pairs & adjacency) / len(natural_pairs)
                                                if natural_pairs else 1.0),
                           baseline_adjacent_pairs=len(natural_pairs), adjacent_kept=len(natural_pairs & adjacency),
                           baseline_correct=baseline_score["correct"], baseline_own_id=baseline_score["own_id"],
                           reference_adjacent_pairs=len(reference_pairs),
                           reference_matched_adjacency=len(matched_adjacency),
                           reference_adjacency_recall=(len(matched_adjacency) / len(reference_pairs)
                                                       if reference_pairs else 1.0),
                           lost_reference_matched_adjacency=len(baseline_matched_adjacency - matched_adjacency),
                           build_sha256=arm_receipt["sha256"])
            frame_row["selectors"][arm] = metrics
        rows.append(frame_row)

    groups = {
        "all": rows,
        "train": [row for row in rows if row["split"] == "train"],
        "validation": [row for row in rows if row["split"] == "validation"],
        "fit_family_seen": [row for row in rows if row["fit_family_overlap"]],
        "fit_family_disjoint": [row for row in rows if not row["fit_family_overlap"]],
    }
    summaries = {}
    for group_name, group_rows in groups.items():
        arm_summary = {}
        for arm in ARMS:
            arm_summary[arm] = pooled([row["selectors"][arm] for row in group_rows])
        baseline_summary = pooled([dict(correct=r["baseline_correct"],
                                         correct_id=r["baseline_correct_id"],
                                         own=r["baseline_own"], own_id=r["baseline_own_id"],
                                         missing=r["visible"]-r["baseline_correct"],
                                         extras=r["baseline_outputs"]-r["baseline_correct"],
                                         outputs=r["baseline_outputs"], adjacent_pairs=r["baseline_adjacent_pairs"],
                                         baseline_adjacent_pairs=r["baseline_adjacent_pairs"], adjacent_kept=r["baseline_adjacent_pairs"],
                                         reference_adjacent_pairs=r["reference_adjacent_pairs"],
                                         reference_matched_adjacency=r["baseline_reference_matched_adjacency"],
                                         lost_reference_matched_adjacency=0,
                                         lost_correct=0, lost_correct_id=0, lost_own=0, lost_own_id=0,
                                         baseline_correct=r["baseline_correct"], baseline_own_id=r["baseline_own_id"])
                                    for r in group_rows])
        summaries[group_name] = dict(frames=len(group_rows), families=len({r["family"] for r in group_rows}),
                                     visible=sum(r["visible"] for r in group_rows),
                                     baseline=baseline_summary, selectors=arm_summary,
                                     random_80_percent_thinning=random_thinning_expectation(group_rows))
    result = dict(run_id="product-neighbor-filter-36", cohort_sha256=digest(COHORT),
                  source_receipt_sha256=digest(source_receipt_path), baseline_scores_sha256=digest(baseline_receipt_path),
                  command=f"{sys.executable} {Path(__file__)} --root {args.root} --out {args.out}",
                  python_executable=sys.executable, dataset_root=str(args.root),
                  wide_multiplier_checkpoint_sha256=baseline_receipt["checkpoint_sha256"],
                  native_rgb_reference_checkpoint_sha256=baseline_receipt["native_rgb_checkpoint_sha256"],
                  affine_calibration_sha256=baseline_receipt["affine_calibration_sha256"],
                  chart_cache_receipt_sha256=baseline_receipt["cache_receipt_sha256"],
                  filter_code_sha256=source_receipt["selector_sha256"],
                  filter_run_seconds=source_receipt["filter_seconds"],
                  source_generation_seconds=source_receipt["source_seconds"],
                  source_device=source_receipt["device"],
                  scorer_code_sha256=digest(Path(__file__)), fit_manifest_sha256=digest(FIT),
                  frame_count=len(rows), fit_family_count=len(fit_families),
                  fit_family_overlap=len(fit_families & {row["family"] for row in cohort["frames"]}),
                  frame_overlap=len(set(cohort_ids) & {row["id"] for row in fit["frames"]}),
                  fit_family_disjoint_frames=sum(not row["fit_family_overlap"] for row in rows),
                  registration_policy="Every baseline and filtered output is scored under the saved wide_multiplier registration for that frame. No selector is re-registered. Filtered builds must be strict coordinate subsets with unchanged per-block metadata.",
                  output_policy="Each filter retains exactly ceil(0.80 * natural wide_multiplier output count) coordinates per frame.",
                  elapsed_label_scoring_seconds=perf_counter()-started,
                  groups=summaries, frames=rows)
    args.out.mkdir(parents=True, exist_ok=True)
    output = args.out / "scores.json"
    output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(output), "frames": len(rows), "groups": summaries,
                      "scorer_sha256": result["scorer_code_sha256"]}, indent=2), flush=True)


if __name__ == "__main__":
    main()
