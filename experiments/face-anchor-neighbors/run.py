"""Compare an archived chart with a single exact unit-face quad on a frozen panel."""

import argparse
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
from PIL import Image

from measure import align, grade, reference_neighbors, select_anchor
from proposals import KEEP, OFFSETS, UNIT, anchor_grids, project, propose, translate
from training.dataset import digest, frame


PANEL_SHA = "b4215818351ba4409f8f440ef33215f5a040a6156d3f43a022108f125a45f82e"
SOURCE_SHA = "053424cc307db3b86f6d1291c4317c0c8254df8fd102097e90efe82f96ba4e5e"
PER_FRAME = 8


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def check(path, expected):
    if digest(path) != expected:
        raise ValueError(f"Frozen input changed: {path}")
    return path


def archive(entry, source, directory, charts, builds):
    name = entry["id"]
    ranks = check(directory / "source" / f"{name}.json.gz", source["source_rankings_sha256"])
    samples = check(directory / "source" / f"{name}.npz", source["sample_coordinates_sha256"])
    chart = check(charts / name / "charts.json", source["chart_sha256"])
    build = check(builds / f"{name}.json", source["adjacency_build_sha256"])
    size = np.array(read(build)["evidence_size"])
    if source["rgb_sha256"] != entry["files"]["rgb.png"]:
        raise ValueError(f"Source RGB receipt disagrees with panel: {name}")
    chart_by_id = {row["id"]: row for row in read(chart)["charts"]}
    cells = {}
    with gzip.open(ranks, "rt", encoding="utf-8") as stream:
        for index, row in enumerate(map(json.loads, stream)):
            candidate = row.get("chart")
            if candidate:
                key = candidate["id"], *candidate["uv"]
                cells.setdefault(key, (index, row["evidence_xy"]))
    with np.load(samples, allow_pickle=False) as stored:
        quads = stored["quad"]
        sample_xy = stored["xy"]
    all_rows = []
    for (cid, u, v), (index, evidence) in cells.items():
        payload = json.dumps([name, cid, [u, v]], separators=(",", ":"))
        matrix = np.asarray(chart_by_id[cid]["H"]) @ translate([u, v])
        quad = quads[index].astype(float)
        if not np.allclose(project(matrix, UNIT), quad, atol=2e-4, rtol=0):
            raise ValueError(f"Crop quad differs from archived chart: {name} {(cid, u, v)}")
        retained = float(((sample_xy[index] >= 0).all(axis=-1)).mean())
        all_rows.append(dict(chart=cid, uv=(u, v), matrix=matrix, quad=quad, evidence=evidence,
                             chart_confidence=chart_by_id[cid].get("confidence", 0.), retained=retained,
                             selection_sha256=hashlib.sha256(payload.encode()).hexdigest()))
    return size, all_rows


def matched_frame(dataset, entry, source, directory, charts, builds, out):
    start = perf_counter()
    size, cells = archive(entry, source, directory, charts, builds)
    rgb_path, owners, visible = frame(dataset, entry, entry["split"])
    with Image.open(rgb_path) as image:
        rgb = np.asarray(image.convert("RGB"))
    width, height = rgb.shape[1::-1]
    for cell in cells:
        x, y = np.floor((np.asarray(cell["evidence"]) + .5) * [width, height] / size).astype(int)
        cell["native_anchor_xy"] = int(x), int(y)
    labels = read(rgb_path.with_name("labels.json"))
    faces = {row["id"]: row for row in labels["faces"]}
    blocks = {row["id"]: row for row in labels["blocks"]}
    result = dict(id=entry["id"], split=entry["split"], family=entry["family"], layout=entry["layout"],
                  source_cells=len(cells), visible_face_shapes=dict(Counter(
                      row["geometry_kind"] for row in visible.values())),
                  label_hashes={name: entry["files"][name] for name in ("labels.json", "labels.npz")})
    screened = sorted(cells, key=lambda cell: cell["selection_sha256"])[:PER_FRAME]
    chosen = select_anchor(screened, owners, faces, blocks)
    if chosen is None:
        return result | dict(availability="no_eligible_complete_face" if cells else "no_archived_cells")
    cell, anchor, stratum, metrics = chosen
    quad = align(np.asarray(anchor["corners_px"]), cell["quad"])
    grids = {"archived_chart_extrapolated": cell["matrix"]} | anchor_grids(quad)
    frozen = {name: propose(rgb, grid) for name, grid in grids.items()}
    chart_uv = {tuple(other["uv"]) for other in cells if other["chart"] == cell["chart"]}
    base_uv = np.asarray(cell["uv"])
    frozen["archived_chart_observed"] = [
        row | dict(archived=True) if tuple(base_uv + row["offset"]) in chart_uv else
        dict(offset=row["offset"], status="missing_archived_cell", kept=False)
        for row in frozen["archived_chart_extrapolated"]
    ]
    archived = [row for row in frozen["archived_chart_observed"] if row["status"] == "valid"]
    for rank, row in enumerate(sorted(archived, key=lambda row: -row["rgb_score"])):
        row["kept"] = rank < KEEP
    write(out / "proposals" / (entry["id"] + ".json"), dict(oracle_input_quad=quad.tolist(), arms=frozen))
    targets = reference_neighbors(anchor, quad, faces, blocks)
    archived_reference_owners = {int(owners[y, x]) for x, y in [cell["native_anchor_xy"] for cell in cells]}
    target_rows = []
    for offset, fid in sorted(targets.items()):
        face = faces[fid]
        block = blocks[face["block"]]
        block_name = block["block_id"].removeprefix("minecraft:")
        smooth = block_name.endswith(("_concrete", "_terracotta")) and "glazed" not in block_name
        target_rows.append(dict(offset=offset, face=fid, visible_pixels=face["visible_pixels"],
                                archived_owner=fid in archived_reference_owners, smooth_material=smooth,
                                same_connected_surface=face["surface_id"] == anchor["surface_id"]))
    grades = {name: grade(rows, owners, anchor, targets, faces, blocks) for name, rows in frozen.items()}
    return result | dict(availability="eligible", stratum=stratum, archived_cell=dict(
        chart=cell["chart"], uv=cell["uv"], evidence=cell["evidence"], selection_sha256=cell["selection_sha256"],
        metrics=metrics), face=dict(id=anchor["id"], direction=anchor["direction"], block_id=blocks[
            anchor["block"]]["block_id"], geometry=blocks[anchor["block"]]["geometry_kind"]),
        targets=target_rows, arms=grades, seconds=perf_counter() - start)


def counts(rows, targets):
    valid = [row for row in rows if row["status"] == "valid"]
    centers = Counter(row["center_class"] for row in valid)
    pixel_classes = Counter()
    for row in valid:
        pixel_classes.update(row["pixel_classes"])
    qualified = [row for row in valid if row.get("unique_qualified")]
    recovered = {row["matched_face"] for row in qualified}
    row = Counter(slots=len(rows), valid=len(valid), reference_faces=len(targets), unique_qualified_faces=len(recovered),
                  qualified_proposals=len(qualified), intended_offset_qualified=sum(
                      row["matched_face"] == row["intended_face"] for row in qualified),
                  recall_no_archived_owner=sum(target["face"] in recovered for target in targets
                                               if not target["archived_owner"]),
                  denominator_no_archived_owner=sum(not target["archived_owner"] for target in targets),
                  recall_smooth=sum(target["face"] in recovered for target in targets if target["smooth_material"]),
                  denominator_smooth=sum(target["smooth_material"] for target in targets),
                  recall_radius1=sum(target["face"] in recovered for target in targets if max(map(abs, target["offset"])) == 1),
                  denominator_radius1=sum(max(map(abs, target["offset"])) == 1 for target in targets),
                  recall_radius3=sum(target["face"] in recovered for target in targets if max(map(abs, target["offset"])) == 3),
                  denominator_radius3=sum(max(map(abs, target["offset"])) == 3 for target in targets),
                  qualified_one_axis=sum(0 in row["offset"] for row in qualified),
                  qualified_two_axes=sum(0 not in row["offset"] for row in qualified),
                  valid_one_axis=sum(0 in row["offset"] for row in valid),
                  valid_two_axes=sum(0 not in row["offset"] for row in valid))
    row["unqualified_background_or_parallel_other_depth"] = sum(
        not proposal.get("unique_qualified") and proposal["center_class"] in {"background", "parallel_other_depth"}
        for proposal in valid
    )
    row.update({"center/" + key: value for key, value in centers.items()})
    row.update({"pixel/" + key: value for key, value in pixel_classes.items()})
    row.update({"invalid/" + key: value for key, value in Counter(
        row["status"] for row in rows if row["status"] != "valid").items()})
    return row


def summarize(frames):
    shapes = Counter()
    for row in frames:
        shapes.update(row["visible_face_shapes"])
    summary = dict(frames=len(frames), availability=dict(Counter(row["availability"] for row in frames)),
                   layout_count=len({row["layout"] for row in frames}),
                   family_count=len({row["family"] for row in frames}), visible_face_shapes=dict(shapes), strata={})
    eligible = [row for row in frames if row["availability"] == "eligible"]
    for stratum in ["all", "good", "undersized", "intermediate"]:
        selected = [row for row in eligible if stratum in ("all", row["stratum"])]
        stats = dict(anchors=len(selected), families=len({row["family"] for row in selected}),
                     layouts=len({row["layout"] for row in selected}), arms={})
        summary["strata"][stratum] = stats
        for name in sorted({key for row in selected for key in row["arms"]}):
            stats["arms"][name] = {}
            for mode in ("all_slots", "rgb_top16", "matched_observed_count"):
                total = Counter()
                samples = []
                for row in selected:
                    proposals = row["arms"][name]
                    if mode == "rgb_top16":
                        proposals = [proposal for proposal in proposals if proposal.get("kept")]
                    elif mode == "matched_observed_count":
                        common = sum(proposal.get("kept", False) for proposal in row["arms"]["archived_chart_observed"])
                        valid = [proposal for proposal in proposals if proposal["status"] == "valid"]
                        proposals = sorted(valid, key=lambda proposal: -proposal["rgb_score"])[:common]
                    total.update(counts(proposals, row["targets"]))
                    samples.extend(proposal for proposal in proposals if "matched_face" in proposal)
                metrics = {}
                for key in ("ownership", "visible_coverage", "area_ratio", "uv_rms"):
                    values = [entry[key] for entry in samples if entry[key] is not None]
                    metrics[key] = dict(median=median(values) if values else None, measured=len(values))
                stats["arms"][name][mode] = dict(total) | {"best_overlapping_target_metrics": metrics}
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("dataset", "panel", "material", "out"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--charts", type=Path)
    parser.add_argument("--builds", type=Path)
    parser.add_argument("--prefix", type=int)
    args = parser.parse_args()
    start = perf_counter()
    panel = read(check(args.panel, PANEL_SHA))
    source = read(check(args.material / "source-receipt.json", SOURCE_SHA))
    sources = {row["id"]: row for row in source["frames"]}
    if (source["label_access"] or not source["complete"] or source["panel_sha256"] != PANEL_SHA
            or sources.keys() != {row["id"] for row in panel["frames"]}):
        raise ValueError("Expected matching complete frozen source execution")
    charts = args.charts or Path(source["paths"]["charts"])
    builds = args.builds or Path(source["paths"]["builds"])
    (args.out / "proposals").mkdir(parents=True, exist_ok=False)
    rows = []
    for entry in panel["frames"][:args.prefix]:
        row = matched_frame(args.dataset, entry, sources[entry["id"]], args.material, charts, builds, args.out)
        rows.append(row)
        print(f"{len(rows):02d} {entry['id']} {row.get('stratum', row['availability'])}", flush=True)
    receipt = dict(panel_sha256=PANEL_SHA, source_receipt_sha256=SOURCE_SHA, prefix=args.prefix,
                   offsets=OFFSETS, rgb_keep=KEEP, reference_anchor_selection=True, device="CPU",
                   code_sha256={name: digest(Path(__file__).with_name(name)) for name in
                                ("run.py", "proposals.py", "measure.py")}, seconds=perf_counter() - start,
                   summary=summarize(rows))
    write(args.out / "grades.json", rows)
    write(args.out / "summary.json", receipt)


if __name__ == "__main__":
    main()
