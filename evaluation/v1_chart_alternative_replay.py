"""Replay proof-eligible Appearance Grid charts through the archived assembly and writer."""

import argparse
import json
import os
from pathlib import Path
from time import perf_counter

from evaluation.v1_chart_alternatives import ATLAS_SHA256, LEGACY_REVISION, check, digest, read


def accepted_edges(record, target, exported_only=True):
    selected = set(record["selected_origins"])
    return [join for join in record["joins"] if join["kind"] == "edge"
            and (target is None or target in join["chart_ids"])
            and (not exported_only or set(join["chart_ids"]) <= selected)]


def edge_audit(record, baseline, target, np):
    old = {}
    for join in accepted_edges(baseline, target):
        pair = tuple(sorted(join["chart_ids"]))
        old.setdefault(pair, []).extend(np.asarray(join["image_edges"]))
    rows = []
    for join in accepted_edges(record, target):
        pair = tuple(sorted(join["chart_ids"]))
        segments = join["image_edges"]
        same = 0
        for segment in map(np.asarray, segments):
            same += any(min(np.linalg.norm(segment - previous, axis=1).max(),
                            np.linalg.norm(segment - previous[::-1], axis=1).max()) <= 2.5
                        for previous in old.get(pair, []))
        rows.append(dict(charts=pair, edge_segments=len(segments), archived_baseline_segments=same,
                         new_segments=len(segments) - same, image_segments=segments))
    return dict(exported_cross_face_joins=len(accepted_edges(record, None)),
                accepted_cross_face_joins_all_components=len(accepted_edges(record, None, exported_only=False)),
                changed_chart_joins=rows,
                changed_chart_edge_segments=sum(row["edge_segments"] for row in rows),
                changed_chart_baseline_segments=sum(row["archived_baseline_segments"] for row in rows),
                changed_chart_new_segments=sum(row["new_segments"] for row in rows))


def metric_sets(cells, shift, owners, visible, truth, cell_owner):
    registered = {tuple(a + b for a, b in zip(cell["xyz"], shift, strict=True)): cell for cell in cells}
    hits = registered.keys() & truth.keys()
    typed = {point for point in hits if registered[point]["block"] == truth[point]}
    own = {point for point in hits if cell_owner(registered[point], owners, visible) == point}
    return dict(registered=registered, correct=hits, correct_id=typed, own=own, own_id=own & typed,
                extras=registered.keys() - truth.keys())


def tally(sets, truth, base):
    fields = ("correct", "correct_id", "own", "own_id", "extras")
    out = {name: len(sets[name]) for name in fields}
    for name in fields:
        out[name + "_gained"] = len(sets[name] - base[name])
        out[name + "_lost"] = len(base[name] - sets[name])
    common = sets["registered"].keys() & base["registered"].keys()
    material_same = sum(sets["registered"][point]["block"] == base["registered"][point]["block"]
                        for point in common)
    denominator = len(truth) + len(sets["registered"])
    return dict(**out, missing=len(truth) - out["correct"],
                decoded_blocks=len(sets["registered"]), incumbent_positions_preserved=len(common),
                incumbent_position_ids_preserved=material_same,
                placement_f1=2 * out["correct"] / denominator if denominator else 1,
                position_id_f1=2 * out["correct_id"] / denominator if denominator else 1)


def score_replay(args):
    for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[key] = "1"
    os.environ["MCIR_PREPARED_ATLAS_26_3"] = str(args.atlas)
    import sys
    sys.dont_write_bytecode = True
    sys.path[:0] = [str(args.legacy), str(args.runtime / "opencv-4.12.0.88"),
                    str(args.runtime / "onnxruntime-1.23.2")]
    import cv2
    import numpy as np
    from PIL import Image
    from evaluation.v1_hybrid_pilot import cell_owner, legacy_tools, load_cells
    from training.dataset import frame

    cv2.setNumThreads(1)
    tools = legacy_tools(args.legacy, args.runtime)
    from benchmark.floating_selective_replay import assemble_arm
    from benchmark.mask_blocks import decoded_pack
    from runtime.mode import image_only

    check(args.atlas / "atlas.json", ATLAS_SHA256)
    start = perf_counter()
    candidates = read(args.candidates)
    replay_path = args.replay / "scores.json"
    check(replay_path, candidates["replay_sha256"])
    check(args.snapshot, candidates["snapshot_sha256"])
    if candidates["legacy_revision"] != LEGACY_REVISION or candidates["atlas_sha256"] != ATLAS_SHA256:
        raise ValueError("Candidate receipts did not use the pinned legacy source and atlas")
    prior = {entry["id"]: entry for entry in read(replay_path)["frames"]}
    frames = {entry["id"]: entry for entry in read(args.snapshot)["frames"]}
    args.work.mkdir(parents=True, exist_ok=False)
    rows = []
    for case in candidates["frames"]:
        eligible = [variant for variant in case["alternatives"] if variant["passed_selector_proof"]]
        if not eligible:
            continue
        identifier, target = case["id"], case["chart"]
        original = args.replay / identifier / "build"
        image_path = original.parent / "screenshot.png"
        check(image_path, case["image_sha256"])
        for path, name in (("source-handoff/surfaces.json", "surfaces"), ("charts.json", "charts"),
                           ("assembly.json", "assembly"), ("oriented-charts.json", "oriented"),
                           ("decisions.json", "decisions"), ("reconstruction.zip", "pack")):
            check(original / path, case[name + "_sha256"])
        packet = read(original / "charts.json")
        planes = read(original / "source-handoff/surfaces.json")["planes"]
        archived_assembly = read(original / "assembly.json")
        decisions = read(original / "decisions.json")
        with Image.open(image_path) as im:
            rgb = np.asarray(im.convert("RGB"))
        private = args.work / identifier
        private.mkdir()

        def assemble(charts, label):
            destination = private / label
            with image_only():
                record = assemble_arm(dict(packet, charts=charts), planes, rgb, {}, 2.5, destination,
                                      save_trace=True, appearance_join=True, coplanar_placement=True,
                                      projected_material=True, selected_orientation=True)
            pack = destination / "reconstruction.zip"
            pack_sha = digest(pack)
            cells, _, hashes = load_cells(destination, pack_sha, tools)
            return record, cells, hashes

        no_op, base_cells, no_op_hashes = assemble(packet["charts"], "no-op")
        if decoded_pack(private / "no-op/reconstruction.zip") != decoded_pack(original / "reconstruction.zip"):
            raise ValueError(f"No-op did not reproduce decoded V1 positions and IDs: {identifier}")
        if no_op["selected_origins"] != archived_assembly["selected_origins"]:
            raise ValueError(f"No-op selected origins differ from the archived pack: {identifier}")
        source_builds = []
        for index, alternative in enumerate(eligible, start=1):
            replacement = alternative["chart"]
            if replacement["id"] != target or sum(chart["id"] == target for chart in packet["charts"]) != 1:
                raise ValueError(f"Expected exactly one matching chart to replace on {identifier}")
            charts = [replacement if chart["id"] == target else chart for chart in packet["charts"]]
            record, cells, hashes = assemble(charts, f"alternative-{index}")
            source_builds.append((alternative, record, cells, hashes))

        # Prediction and decoding finish before labels enter the paired scores.
        rgb_path, owners, visible = frame(args.root, frames[identifier], "train")
        check(rgb_path, case["image_sha256"])
        truth = {tuple(block["xyz_world"]): block["block_id"] for block in visible.values()}
        registration = prior[identifier]["registration"]
        base = metric_sets(base_cells, registration, owners, visible, truth, cell_owner)
        baseline = tally(base, truth, base)
        if any(baseline[key] != prior[identifier][key] for key in ("correct", "missing", "extras", "correct_id")):
            raise ValueError(f"Fixed-translation controls did not match the archived score: {identifier}")
        scores = [dict(name="incumbent", fixed=baseline, artifacts=no_op_hashes,
                       joins=edge_audit(no_op, archived_assembly, target, np))]
        for alternative, record, cells, hashes in source_builds:
            sets = metric_sets(cells, registration, owners, visible, truth, cell_owner)
            scores.append(dict(name=alternative["offer"]["name"], method=alternative["method"],
                               fixed=tally(sets, truth, base), artifacts=hashes,
                               chosen_charts=record["selected"], changed_chart_selected=target in record["selected"],
                               joins=edge_audit(record, archived_assembly, target, np)))
        chooser = max(scores, key=lambda arm: tuple(arm["fixed"][key] for key in (
            "own_id", "own", "correct_id", "correct")) + (-arm["fixed"]["extras"],))
        rows.append(dict(id=identifier, family=case["family"], chart=target, registration=registration,
                         no_op_decoded_match=True, legacy_pair_refits=decisions.get("pair"),
                         baseline_pack_sha256=case["pack_sha256"], arms=scores,
                         best_reference_choice=chooser["name"], chooser_fixed=chooser["fixed"]))
        print(f"{identifier}: no-op matched, {len(source_builds)} alternatives scored", flush=True)
    choices = sum(len(row["arms"]) - 1 for row in rows)
    if not choices:
        raise ValueError("No proof-eligible offered charts to replay")
    counts = ("correct", "correct_id", "own", "own_id", "missing", "extras")
    return dict(
        scope="One proof-eligible source offer replaces one archived wall chart per replay. All remaining "
              "charts, RGB, and planes are frozen. Source assembly and the Java writer run normally.",
        scoring="Every set and photographed owner is scored at the archived V1 translation with no refit. "
                "The reference chooser includes the incumbent and prioritizes own+ID, own, correct+ID, "
                "correct position, then fewer extras, keeping the incumbent in an exact tie.",
        edge_audit="Exported cross-face joins are solver-accepted edge joins whose charts both reach the export. "
                   "A segment is old if the same source chart pair has a baseline-exported accepted segment "
                   "with both endpoints within 2.5 px, with either endpoint ordering. These edges help assemble "
                   "the build, and their counts are not independent ranking evidence.",
        candidates_sha256=digest(args.candidates), snapshot_sha256=digest(args.snapshot),
        old_v1_receipt_sha256=digest(replay_path), evaluator_sha256=digest(Path(__file__)),
        legacy_revision=LEGACY_REVISION, atlas_sha256=ATLAS_SHA256,
        frames=rows, candidate_replays=choices,
        incumbent_totals={key: sum(row["arms"][0]["fixed"][key] for row in rows) for key in counts},
        reference_chooser_totals={key: sum(row["chooser_fixed"][key] for row in rows) for key in counts},
        elapsed_seconds=perf_counter() - start,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "snapshot", "atlas", "legacy", "runtime", "replay", "candidates", "work", "out"):
        parser.add_argument("--" + name, type=lambda value: Path(value).resolve(), required=True)
    args = parser.parse_args()
    if args.out.exists() or args.work.exists():
        parser.error("Use fresh private replay and report paths")
    result = score_replay(args)
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
