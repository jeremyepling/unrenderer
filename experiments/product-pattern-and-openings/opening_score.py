"""Score staged opening filters with frozen parent translations and fixed landmarks."""

import argparse
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from opening_filter import (
    COHORT, COHORT_SHA, DATASET_ROOT, DEFAULT_OUT, MULTIPLIER, PREVIOUS_RUN, PROTOCOL_PATH,
    output_order, read, serialize, subset, write,
)

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "product-neighbor-filter"))
from review_builds import (CELL, colors, coordinates, draw_views, inspect_cells, inspect_landmarks)
from evaluation.depth_prior_pilot import fixed_score
from training.dataset import digest, frame


LANDMARKS = Path(__file__).resolve().parents[1] / "product-neighbor-filter" / "landmarks.json"
METRICS = ("outputs", "correct", "correct_id", "own", "own_id", "extras", "missing")
ORACLE = "oracle_exact"


def pooled(rows, arms):
    result = {}
    for arm in arms:
        totals = {key: sum(row["scores"][arm][key] for row in rows) for key in METRICS}
        totals["visible"] = totals["correct"] + totals["missing"]
        denom = totals["visible"] + totals["outputs"]
        totals["position_f1"] = 2 * totals["correct"] / denom if denom else 1.
        totals["position_id_f1"] = 2 * totals["correct_id"] / denom if denom else 1.
        result[arm] = totals
    return result


def sheet(rgb, reference, models, camera, atlas, out):
    if atlas is None:
        return
    labels = ("Visible reference", "Votes and adjacency", "Depth soft", "Depth priority")
    shown = (reference, *(models[arm] for arm in ("adjacency", "depth_soft", "depth_priority")))
    palette = colors(atlas, set.union(*(set(model.values()) for model in shown)))
    rotation = np.asarray(camera["world_to_camera_rotation"])
    front = -rotation[2]
    side = front * .58 + rotation[0] * .83 + np.array([0, .24, 0])
    width, height = CELL
    title = ImageFont.truetype("C:/Windows/Fonts/segoeuib.ttf", 20)
    label = ImageFont.truetype("C:/Windows/Fonts/segoeui.ttf", 16)
    canvas = Image.new("RGB", (width * len(shown), 2 * height + 218), "white")
    draw = ImageDraw.Draw(canvas)
    with Image.open(rgb) as photo:
        photo.thumbnail((300, 165))
        canvas.paste(photo, (10, 5))
    draw.text((295, 12), rgb.parent.name, font=title, fill="black")
    draw.text((295, 46), "Same scale and parent translation. All emitted blocks are included.", font=label, fill="black")
    draw.text((295, 74), "Top row follows the screenshot. Bottom row shows depth.", font=label, fill="black")
    for col, heading in enumerate(labels):
        draw.text((col * width + 10, 172), heading, font=title, fill="black")
    for row, direction in enumerate((front, side)):
        for column, image in enumerate(draw_views(shown, direction, palette)):
            canvas.paste(image, (column * width, 205 + row * (height + 3)))
    canvas.save(out, quality=92)


def score(args):
    start = perf_counter()
    protocol = read(PROTOCOL_PATH)
    receipt_path = args.out / "source-receipt.json"
    receipt = read(receipt_path)
    if (not receipt["complete"] or receipt["protocol_sha256"] != digest(PROTOCOL_PATH)
            or receipt["protocol"] != protocol):
        raise ValueError("Expected pre-staged builds and an unchanged source protocol")
    for experiment in ("sky", "chart", "axis"):
        key = f"{experiment}_protocol_sha256"
        path = PROTOCOL_PATH.with_name(f"opening_{experiment}_protocol.json")
        if key in receipt and receipt[key] != digest(path):
            raise ValueError(f"Exploratory {experiment} settings changed after source staging")
    if digest(args.cohort) != COHORT_SHA or digest(LANDMARKS) != protocol["prior_landmarks_sha256"]:
        raise ValueError("Opening panel or frozen landmarks changed")
    parent_score_path = args.prior / "scores.json"
    parent_rows = {row["id"]: row for row in read(parent_score_path)["frames"]}
    panel = read(args.prior / "panel.json")
    panel_entries = {row["id"]: row for row in panel["frames"]}
    cohort_ids = [row["id"] for row in read(args.cohort)["frames"]]
    if (len(cohort_ids) != 36 or [row["id"] for row in receipt["frames"]] != cohort_ids
            or set(parent_rows) != set(cohort_ids) or set(panel_entries) != set(cohort_ids)):
        raise ValueError("Cohort, parent build, source panel and output receipt must cover exactly 36 frames")
    landmarks = read(LANDMARKS)
    landmark_scores = {}
    rows = []
    arms = ("parent", *receipt["arms"], ORACLE)
    oracle_dir = args.out / ORACLE
    oracle_dir.mkdir(exist_ok=True)
    for source in receipt["frames"]:
        name = source["id"]
        entry = parent_rows[name]
        baseline = entry["scores"]["ordinary"][MULTIPLIER]
        shift = tuple(baseline["registration"])
        parent_path = args.prior / "builds" / MULTIPLIER / f"{name}.json"
        if digest(parent_path) != source["parent_sha256"]:
            raise ValueError(f"Parent build changed for {name}")
        parent = read(parent_path)
        parent_blocks = {tuple(block["xyz"]): block for block in parent["blocks"]}
        if len(parent_blocks) != source["candidates"] or source["budget"] != (4 * len(parent_blocks) + 4) // 5:
            raise ValueError(f"Invalid source candidate or output budget for {name}")
        builds = {"parent": parent}
        for arm in receipt["arms"]:
            path = args.out / arm / parent_path.name
            if digest(path) != source["arms"][arm]["sha256"]:
                raise ValueError(f"Staged build changed for {arm}/{name}")
            builds[arm] = read(path)
            blocks = builds[arm]["blocks"]
            if (len(blocks) != source["budget"] or len({tuple(b["xyz"]) for b in blocks}) != len(blocks)
                    or any(parent_blocks.get(tuple(block["xyz"])) != block for block in blocks)):
                raise ValueError(f"Invalid staged subset for {arm}/{name}")

        rgb, face_owners, visible = frame(args.root, entry, entry["split"])
        truth = {tuple(block["xyz_world"]): block["block_id"] for block in visible.values()}
        evidence_path = args.out / "evidence" / f"{name}.npz"
        if digest(evidence_path) != source["evidence_sha256"]:
            raise ValueError(f"Staged source depth evidence changed for {name}")
        xyz = np.asarray(list(parent_blocks))
        exact = np.asarray([tuple(point) in truth for point in xyz + shift])
        confidence = np.array([block["material_score"] for block in parent["blocks"]])
        with np.load(evidence_path, allow_pickle=False) as evidence:
            priority = output_order(xyz, confidence, evidence["adjacency"], ~exact)
            eligible = evidence["eligible"]
        builds[ORACLE] = subset(parent, priority, source["budget"])
        oracle_path = oracle_dir / parent_path.name
        oracle_path.write_bytes(serialize(builds[ORACLE]))
        metrics = {arm: dict(fixed_score(entry, build, face_owners, visible, truth, shift), outputs=len(build["blocks"]))
                   for arm, build in builds.items()}
        if any(metrics["parent"][key] != baseline[key] for key in METRICS if key != "outputs"):
            raise ValueError(f"Frozen parent did not replay at the original shift for {name}")
        if metrics[ORACLE]["correct"] != min(int(exact.sum()), source["budget"]):
            raise ValueError(f"Equal-budget position oracle failed for {name}")
        rows.append(dict(id=name, family=entry["family"], fit_seen=entry["fit_family_overlap"],
                         scores=metrics, eligible_exact=int((eligible & exact).sum()),
                         eligible_extra=int((eligible & ~exact).sum()), oracle_sha256=digest(oracle_path)))
        if name in landmarks:
            pinned_entry = panel_entries[name]
            labels_path = rgb.parent / "labels.json"
            native_npz = rgb.parent / "labels.npz"
            world_path = rgb.parent / "world-readback.json"
            if any(digest(path) != pinned_entry["files"][path.name]
                   for path in (labels_path, native_npz, world_path)):
                raise ValueError(f"Frozen landmark labels or world readback changed for {name}")
            camera = read(labels_path)["camera"]
            models = {arm: coordinates(build, shift) for arm, build in builds.items()}
            with np.load(native_npz, allow_pickle=False) as arrays:
                rays = inspect_landmarks(landmarks[name], face_owners, arrays["depth_z"],
                                         visible, camera, dict(reference=truth, **models))
            world = {tuple(block[axis] for axis in "xyz") for block in read(world_path)}
            landmark_scores[name] = dict(cells=inspect_cells(landmarks[name], world, truth, models),
                                         screenshot_windows=rays)
            sheet(rgb, truth, models, camera, args.atlas, args.out / f"{name}.jpg")

    summaries = {
        "all": pooled(rows, arms),
        "fit_family_disjoint": pooled([row for row in rows if not row["fit_seen"]], arms),
    }
    result = dict(frames=rows, summaries=summaries, elapsed_seconds=perf_counter() - start,
                  scorer_sha256=digest(Path(__file__)), source_receipt_sha256=digest(receipt_path),
                  parent_score_sha256=digest(parent_score_path), landmark_sha256=digest(LANDMARKS),
                  protocol=protocol, command=[sys.executable, *sys.argv])
    write(args.out / "scores.json", result)
    write(args.out / "landmark-scores.json", landmark_scores)
    print(json.dumps(summaries, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name, default in (("root", DATASET_ROOT), ("prior", PREVIOUS_RUN), ("cohort", COHORT),
                          ("out", DEFAULT_OUT), ("atlas", None)):
        parser.add_argument("--" + name, type=Path, default=default)
    score(parser.parse_args())


if __name__ == "__main__":
    main()
