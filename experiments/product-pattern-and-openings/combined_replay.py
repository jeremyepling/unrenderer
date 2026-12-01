"""Replay pattern naming on fixed adjacency and soft-depth builds, then score after source staging."""

import copy
import gzip
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import torch

HERE = Path(__file__).resolve().parent
CHECKOUT = HERE.parents[1]
REPO = Path(r"C:\code\minecraft\unrenderer")
RUN = REPO / "runs/product-pattern-and-openings-36"
OPEN = RUN / "opening"
OUT = OPEN / "replay/combined"
DATA = Path(r"D:\MinecraftDatasets\visible-block-training-v1")
FIT = Path(r"C:\code\minecraft\unrenderer-worktrees\specialist-evidence\datasets\camera-relative\train.json")
PYTHON = Path(r"C:\code\minecraft\minecraft-image-reconstruction\runs\front100-pretrained-pilot\depth\venv\Scripts\python.exe")
BASE_CAMERA_SCORES = REPO / "runs/product-camera-texture-36/scores.json"
OPEN_FRONTAL_SCORES = OPEN / "scores.json"
SAVED_ADJ_MATERIAL = RUN / "material"

PANELS = {
    "frontal": {
        "panel": REPO / "runs/product-camera-texture-36/panel.json",
        "charts": REPO / "runs/product-camera-texture-36/charts",
        "opening_root": OPEN,
        "opening_scores": OPEN_FRONTAL_SCORES,
        "material_adjacency": RUN / "material",
        "expected_frames": 36,
    },
    "angle": {
        "panel": RUN / "transfer/panel.json",
        "charts": RUN / "transfer/charts",
        "opening_root": OPEN / "angle",
        "opening_scores": OPEN / "angle/scores.json",
        "material_adjacency": RUN / "material-transfer-angle",
        "expected_frames": 8,
    },
    "lighting": {
        "panel": RUN / "transfer-lighting/panel.json",
        "charts": RUN / "transfer-lighting/charts",
        "opening_root": OPEN / "lighting",
        "opening_scores": OPEN / "lighting/scores.json",
        "material_adjacency": RUN / "material-transfer-lighting",
        "expected_frames": 8,
    },
}

NAMING = {
    "pattern_else_legacy": "closed full pattern_then_chroma; legacy RGB if no usable chart",
    "pattern_else_learned": "closed full pattern_then_chroma; learned winner if no usable chart",
}


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def load_rankings(path):
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def select_id(record, policy):
    chart = record.get("chart")
    if chart is not None:
        return chart["full"]["matches"]["closed"]["pattern_then_chroma"]["top"][0]
    if policy == "pattern_else_legacy":
        return record["legacy"]["rgb_closed"][0]
    return record["learned"][0]


def candidate_build(build, records, policy):
    if len(build["blocks"]) != len(records):
        raise ValueError("Frozen ranking count does not match its geometry")
    result = copy.deepcopy(build)
    for source, ranked, output in zip(build["blocks"], records, result["blocks"], strict=True):
        if (source["xyz"], source["evidence_xy"], source["block_id"]) != (
                ranked["xyz"], ranked["evidence_xy"], ranked["learned"][0]):
            raise ValueError("Source ranking changed the coordinate, evidence patch or learned winner")
        output["block_id"] = select_id(ranked, policy)
    return result


def validate_name_only(source, changed):
    if source.keys() != changed.keys() or source["evidence_size"] != changed["evidence_size"]:
        raise ValueError("Name policy changed build envelope")
    if len(source["blocks"]) != len(changed["blocks"]):
        raise ValueError("Name policy changed output count")
    for before, after in zip(source["blocks"], changed["blocks"], strict=True):
        if {k: v for k, v in before.items() if k != "block_id"} != {
                k: v for k, v in after.items() if k != "block_id"}:
            raise ValueError("Name policy changed position or source evidence metadata")


def prepare_soft_source(name, data):
    panel = read(data["panel"])
    source_receipt = read(data["opening_root"] / "source-receipt.json")
    cache_receipt = read(data["charts"] / "receipt.json")
    cache = {row["id"]: row for row in cache_receipt["frames"]}
    selected = {row["id"]: row for row in source_receipt["frames"]}
    if (not source_receipt["complete"] or not cache_receipt["complete"]
            or len(panel["frames"]) != data["expected_frames"]
            or set(cache) != {row["id"] for row in panel["frames"]}
            or set(selected) != set(cache)):
        raise ValueError(f"Incomplete or mismatched source receipts for {name}")
    selector = dict(complete=True, smoke_prefix=None, label_access=False,
                    panel_sha256=digest(data["panel"]), chart_cache_sha256=digest(data["charts"] / "receipt.json"),
                    selector_arm="depth_soft", frames=[])
    expected_builds = {}
    for entry in panel["frames"]:
        row, chart = selected[entry["id"]], cache[entry["id"]]
        arm = row["arms"]["depth_soft"]
        build_sha = arm["sha256"] if isinstance(arm, dict) else arm
        expected_builds[entry["id"]] = build_sha
        selector["frames"].append(dict(id=entry["id"], rgb_sha256=chart["rgb_sha256"],
                                        charts_sha256=chart["charts_sha256"], field_sha256=chart["field_sha256"],
                                        arms={"depth_soft": {"sha256": build_sha}}))
    stage = OPEN / "replay" if name == "frontal" else data["opening_root"]
    local = OUT / "staging" / name
    local.mkdir(parents=True, exist_ok=True)
    panel_copy = local / "panel.json"
    selector_path = local / "selector.json"
    write(panel_copy, panel)
    write(selector_path, selector)
    rank_out = stage / "material-depth-soft"
    command = None
    if not rank_out.exists():
        env = os.environ.copy()
        env["PYTHONPATH"] = ".;src"
        env["OPENBLAS_NUM_THREADS"] = "1"
        env["OMP_NUM_THREADS"] = "1"
        command = [str(PYTHON), str(HERE / "material_track.py"), "--root", str(DATA),
                   "--panel", str(panel_copy), "--selector", str(selector_path),
                   "--charts", str(data["charts"]), "--builds", str(data["opening_root"] / "depth_soft"),
                   "--selector-arm", "depth_soft", "--out", str(rank_out)]
        result = subprocess.run(command, cwd=CHECKOUT, env=env, text=True, capture_output=True, check=False)
        (local / "material-track.stdout.txt").write_text(result.stdout, encoding="utf-8")
        (local / "material-track.stderr.txt").write_text(result.stderr, encoding="utf-8")
        if result.returncode:
            raise RuntimeError(f"material_track depth_soft failed for {name}: {result.stderr[-2500:]}")
    fresh = read(rank_out / "source-receipt.json")
    if (not fresh["complete"] or fresh["smoke_prefix"] is not None or fresh["label_access"]
            or fresh["selector_sha256"] != digest(selector_path)
            or fresh["panel_sha256"] != digest(panel_copy)
            or fresh["selector_arm"] != "depth_soft"):
        raise ValueError(f"Depth-soft material rank receipt invalid for {name}")
    actual = {row["id"]: row["adjacency_build_sha256"] for row in fresh["frames"]}
    if actual != expected_builds or set(actual) != {row["id"] for row in panel["frames"]}:
        raise ValueError(f"Material ranker did not read exact depth-soft builds for {name}")
    return rank_out, dict(command=[str(value) for value in command] if command else None, panel_sha256=digest(panel_copy),
                           selector_sha256=digest(selector_path), source_receipt_sha256=digest(rank_out / "source-receipt.json"),
                           source_receipt=fresh, reused_existing=command is None)


def pooled(rows):
    sums = {key: sum(row[key] for row in rows) for key in
            ("visible", "outputs", "correct", "correct_id", "own", "own_id", "missing", "extras")}
    denominator = 2 * sums["correct"] + sums["missing"] + sums["extras"]
    sums["position_f1"] = 2 * sums["correct"] / denominator if denominator else 1.0
    sums["position_id_f1"] = 2 * sums["correct_id"] / denominator if denominator else 1.0
    return sums


def score_build(entry, build, registration, root):
    from evaluation.depth_prior_pilot import fixed_score
    from training.dataset import frame

    _, owners, visible = frame(root, entry, entry["split"])
    truth = {tuple(block["xyz_world"]): block["block_id"] for block in visible.values()}
    score = fixed_score(entry, build, owners, visible, truth, registration)
    score["outputs"] = len(build["blocks"])
    score["visible"] = len(truth)
    return score


def main():
    start = perf_counter()
    sys.path.insert(0, str(CHECKOUT / "experiments/product-pattern-and-openings"))
    sys.path.insert(0, str(CHECKOUT / "src"))
    sys.path.insert(0, str(CHECKOUT))
    import numpy as np
    from PIL import Image
    from evaluation.training_report import trace
    from training.dataset import digest as dataset_digest, frame
    from material_rank import PatternAtlas
    from material_track import (ATLAS, BASELINE_SHA256, CHECKPOINT, DATA as TRACK_DATA,
                                rank_frame, read as track_read)
    from unrenderer.native import NativeReader, native_rgb

    if digest(CHECKPOINT) != BASELINE_SHA256 or TRACK_DATA != DATA:
        raise ValueError("Frozen material reader or dataset root changed")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    saved = torch.load(CHECKPOINT, weights_only=True, map_location="cpu")
    vocabulary = saved["materials"]
    model = NativeReader(len(vocabulary), saved.get("coordinate_sizes")).eval()
    model.load_state_dict(saved["weights"])
    atlas = PatternAtlas(ATLAS, vocabulary)

    data = PANELS
    soft_rank_runs = {}
    adjacency_material_receipts = {}
    for panel_name, item in data.items():
        rank_path, provenance = prepare_soft_source(panel_name, item)
        soft_rank_runs[panel_name] = dict(path=rank_path, **provenance)
        adjacency_material_receipts[panel_name] = read(item["material_adjacency"] / "source-receipt.json")
        print(f"Staged source-only soft-depth material ranks: {panel_name}", flush=True)

    # All source material rankings are now complete. Label arrays are opened only from here on.
    fit = read(FIT)
    fit_families = {row["family"] for row in fit["frames"]}
    result_panels = {}
    for panel_name, item in data.items():
        entries = read(item["panel"])["frames"]
        opening_scores = read(item["opening_scores"])
        score_rows = {row["id"]: row for row in opening_scores["frames"]}
        adjacency_material = read(item["material_adjacency"] / "source-receipt.json")
        adjacency_ranks = {row["id"]: row for row in adjacency_material["frames"]}
        soft_receipt = soft_rank_runs[panel_name]["source_receipt"]
        soft_rank_rows = {row["id"]: row for row in soft_receipt["frames"]}
        geom_rows = {}
        frame_rows = []
        build_root = OPEN / "replay/combined" if panel_name == "frontal" else item["opening_root"] / "combined"
        (build_root / "raw").mkdir(parents=True, exist_ok=True)
        for geometry in ("adjacency", "depth_soft"):
            for policy in NAMING:
                (build_root / geometry / policy).mkdir(parents=True, exist_ok=True)

        for entry in entries:
            name = entry["id"]
            old = score_rows[name]
            registration = tuple(old["scores"].get("parent", old["scores"].get("adjacency"))["registration"])
            fit_seen = entry["family"] in fit_families
            geom_scores = old["scores"]
            if tuple(geom_scores["adjacency"]["registration"]) != registration or tuple(geom_scores["depth_soft"]["registration"]) != registration:
                raise ValueError(f"Geometry controls did not retain the parent multiplier shift on {name}")
            blocks_for_frame = {}
            scores_for_frame = {}
            for geometry in ("adjacency", "depth_soft"):
                build_path = item["opening_root"] / geometry / f"{name}.json"
                build = read(build_path)
                source_run = item["material_adjacency"] if geometry == "adjacency" else soft_rank_runs[panel_name]["path"]
                receipt = adjacency_material if geometry == "adjacency" else soft_receipt
                receipt_frame = adjacency_ranks[name] if geometry == "adjacency" else soft_rank_rows[name]
                ranks_path = source_run / "source" / f"{name}.json.gz"
                if digest(ranks_path) != receipt_frame["source_rankings_sha256"]:
                    raise ValueError(f"Material ranking hash mismatch for {geometry}/{name}")
                records = load_rankings(ranks_path)
                if len(records) != len(build["blocks"]):
                    raise ValueError(f"Ranking count mismatch for {geometry}/{name}")
                if geometry == "adjacency":
                    expected_geometry_hash = receipt_frame["adjacency_build_sha256"]
                else:
                    expected_geometry_hash = receipt_frame["adjacency_build_sha256"]
                if expected_geometry_hash and digest(build_path) != expected_geometry_hash:
                    raise ValueError(f"Frozen source geometry hash mismatch for {geometry}/{name}")
                blocks_for_frame[geometry] = (build, records, build_path)
                raw = copy.deepcopy(build)
                scores_for_frame[geometry] = {"raw_learned": score_build(entry, raw, registration, DATA)}
                for policy in NAMING:
                    named = candidate_build(build, records, policy)
                    validate_name_only(build, named)
                    out_path = build_root / geometry / policy / f"{name}.json"
                    write(out_path, named)
                    if len(named["blocks"]) != len(build["blocks"]):
                        raise ValueError("Naming policy changed output budget")
                    scores_for_frame[geometry][policy] = score_build(entry, named, registration, DATA)
            frame_rows.append(dict(id=name, family=entry["family"], split=entry["split"],
                                   fit_family_overlap=fit_seen, registration=registration,
                                   scores=scores_for_frame,
                                   source_build_sha256={g: digest(v[2]) for g, v in blocks_for_frame.items()},
                                   source_rank_sha256={"adjacency": adjacency_ranks[name]["source_rankings_sha256"],
                                                       "depth_soft": soft_rank_rows[name]["source_rankings_sha256"]}))
        groups = {"all": frame_rows,
                  "fit_disjoint": [row for row in frame_rows if not row["fit_family_overlap"]],
                  "fit_seen": [row for row in frame_rows if row["fit_family_overlap"]]}
        panels_summary = {}
        for group, rows in groups.items():
            arms = {}
            for geometry in ("adjacency", "depth_soft"):
                for policy in ("raw_learned", *NAMING):
                    arms[f"{geometry}/{policy}"] = pooled([row["scores"][geometry][policy] for row in rows])
            panels_summary[group] = dict(frames=len(rows), families=len({row["family"] for row in rows}),
                                         totals=arms)
        result_panels[panel_name] = dict(panel_sha256=digest(item["panel"]),
                                         opening_score_sha256=digest(item["opening_scores"]),
                                         material_adjacency_receipt_sha256=digest(item["material_adjacency"] / "source-receipt.json"),
                                         material_soft_receipt_sha256=soft_rank_runs[panel_name]["source_receipt_sha256"],
                                         frames=frame_rows, summaries=panels_summary)

    # Reproduce the existing frontal material control before accepting the integrated table.
    frontal = result_panels["frontal"]["summaries"]["all"]["totals"]
    expected_material = read(SAVED_ADJ_MATERIAL / "scores.json")
    learned_expected = expected_material["summaries"]["all"]["placement"]["own_id"]
    chart_legacy_expected = expected_material["summaries"]["all"]["counts"]["owned"][
        "full_pattern_then_chroma_else_legacy/top1"]
    learned_replay = frontal["adjacency/raw_learned"]["own_id"]
    chart_legacy_replay = frontal["adjacency/pattern_else_legacy"]["own_id"]
    parity = dict(saved_learned_own_id=learned_expected, replay_learned_own_id=learned_replay,
                  saved_chart_legacy_own_id=chart_legacy_expected,
                  replay_chart_legacy_own_id=chart_legacy_replay,
                  learned_matches=learned_expected == learned_replay,
                  chart_legacy_matches=chart_legacy_expected == chart_legacy_replay)
    if not parity["learned_matches"] or not parity["chart_legacy_matches"]:
        raise ValueError(f"Frontal adjacency material parity check failed: {parity}")

    output = HERE / "combined-results.json"
    receipt = dict(run_id="product-pattern-and-openings-36-integrated", code_sha256=digest(Path(__file__)),
                   cohort_sha256=digest(REPO / "runs/product-panel-36/cohort.json"),
                   camera_panel_sha256=digest(REPO / "runs/product-camera-texture-36/panel.json"),
                   wide_multiplier_scores_sha256=digest(BASE_CAMERA_SCORES),
                   wide_multiplier_checkpoint_sha256=read(BASE_CAMERA_SCORES)["checkpoint_sha256"],
                   native_material_checkpoint_sha256=adjacency_material_receipts["frontal"]["checkpoint_sha256"],
                   fit_manifest_sha256=digest(FIT), fit_family_count=len(fit_families),
                   fit_family_overlap=18, fit_family_disjoint_frames=11,
                   scoring_policy="Fixed original wide_multiplier integer translation per image; no re-registration. Same per-panel opening geometry count and saved parent budget. Naming changes block IDs only; coordinates, evidence pixels, score metadata and output count are checked unchanged.",
                   name_policies=NAMING, saved_material_parity=parity,
                   selector_stage_seconds=sum(run["source_receipt"]["elapsed_seconds"] for run in soft_rank_runs.values()),
                   elapsed_total_seconds=perf_counter() - start,
                   source_runs={k: {key: (str(value) if isinstance(value, Path) else value)
                                    for key, value in v.items() if key != "source_receipt"}
                                for k, v in soft_rank_runs.items()}, panels=result_panels)
    write(output, receipt)
    print(json.dumps({"output": str(output), "sha256": digest(output), "parity": parity,
                      "summaries": {name: value["summaries"] for name, value in result_panels.items()}}, indent=2), flush=True)


if __name__ == "__main__":
    main()
