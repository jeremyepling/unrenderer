"""Test genuine partial face extents as rulers on frozen mixed captures."""

import argparse
from collections import Counter, defaultdict
import hashlib
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image

from measure import grade, grid_reference, is_complete
from proposals import KEEP, OFFSETS, UNIT, homography, propose
from run import check, read, write
from training.dataset import digest, frame


PANELS = {
    "development": "9675952400e72361f7d10cf5732316dcf13dc6f60151903f5413aa78844cc69e",
    "secondary": "e413583f535ea2d907784b5e52d40a354c2876486d2cfc51e8f57fc3439e459d",
}


def dimensions(face):
    xyz = np.asarray(face["corners_world"])
    return tuple(round(float(np.linalg.norm(xyz[index] - xyz[0])), 6) for index in (1, 3))


def unit_footprint(face, transform):
    """An oracle unit square projected on the face plane from its owner block."""
    xyz = np.asarray(face["corners_world"])
    axes = np.sign((xyz - xyz[0])[[1, 3]])
    normal_index = np.flatnonzero(face["normal_world"])[0]
    origin = np.asarray(face["xyz_world"], dtype=float)
    origin[normal_index] = xyz[0, normal_index]
    origin += np.maximum(-axes, 0).sum(axis=0)
    corners = origin + UNIT @ axes
    projected = corners @ transform[:, :3].T + transform[:, 3]
    return projected[:, :2] / projected[:, 2, None], axes


def selected_faces(name, faces, blocks):
    eligible = defaultdict(list)
    for face in faces.values():
        if not is_complete(face, 6):
            continue
        shape = blocks[face["block"]]["geometry_kind"]
        extent = "unit_span" if dimensions(face) == (1., 1.) else "sub_unit_span"
        key = hashlib.sha256(f"{name}/{face['id']}".encode()).digest()
        eligible[(shape, extent)].append((key, face))
    return {group: min(choices, key=lambda finalist: finalist[0])[1] for group, choices in eligible.items()}


def evaluate(dataset, panel_name, panel, entry, out):
    name = entry["id"]
    rgb_path, owners, visible = frame(dataset, entry, panel["producer_split"])
    record = read(rgb_path.with_name("frame.json"))
    labels = read(rgb_path.with_name("labels.json"))
    faces = {row["id"]: row for row in labels["faces"]}
    blocks = {row["id"]: row for row in labels["blocks"]}
    transform = np.asarray(labels["camera"]["world_to_pixel_homogeneous"])
    with Image.open(rgb_path) as image:
        rgb = np.asarray(image.convert("RGB"))
    selected = selected_faces(name, faces, blocks)
    frozen = {}
    for (shape, extent), face in sorted(selected.items()):
        actual = np.asarray(face["corners_px"])
        unit, _ = unit_footprint(face, transform)
        group = f"{shape}/{extent}"
        frozen[group] = dict(input_quads=dict(actual_face_as_unit=actual.tolist(), unit_footprint_oracle=unit.tolist()),
                             arms={arm: propose(rgb, homography(UNIT, quad)) for arm, quad in
                                   (("actual_face_as_unit", actual), ("unit_footprint_oracle", unit))})
        if extent == "unit_span" and not np.allclose(actual, unit, atol=1e-5, rtol=0):
            raise ValueError(f"Unit-span face and projected owner footprint mismatch {name}, {face['id']}")
    write(out / "proposals" / f"{name}.json", frozen)
    row = dict(id=name, layout=record["layout"], family=record["family"], panel=panel_name,
               label_hashes={name: record["files"][name] for name in ("labels.json", "labels.npz")},
               visible_blocks_by_shape=dict(Counter(blocks[bid]["geometry_kind"] for bid in
                                                   {block["id"] for block in visible.values()})),
               visible_faces_by_shape=dict(Counter(block["geometry_kind"] for block in visible.values())),
               cases={})
    for (shape, extent), face in sorted(selected.items()):
        group = f"{shape}/{extent}"
        _, axes = unit_footprint(face, transform)
        targets = grid_reference(face, axes, faces)
        cubes = {}
        partials = {}
        for offset, ids in targets.items():
            for fid in ids:
                kind = blocks[faces[fid]["block"]]["geometry_kind"]
                if kind == "full_cube":
                    if offset in cubes:
                        raise ValueError(f"Multiple full faces at {offset} around {name}/{face['id']}")
                    cubes[offset] = fid
                else:
                    partials[fid] = dict(shape=kind, offset=offset, dimensions=dimensions(faces[fid]))
        graded = {arm: grade(proposals, owners, face, cubes, faces, blocks, partials)
                  for arm, proposals in frozen[group]["arms"].items()}
        row["cases"][group] = dict(face=face["id"], dimensions=dimensions(face), direction=face["direction"],
                                   cube_faces=list(cubes.values()), partial_faces=partials, arms=graded)
    return row


def arm_metrics(case, arm, top):
    rows = case["arms"][arm]
    if top:
        rows = [row for row in rows if row.get("kept")]
    valid = [row for row in rows if row["status"] == "valid"]
    cube_hits = {row["matched_face"] for row in valid if row.get("unique_qualified")}
    partial_hits = {part["id"] for row in valid for part in row.get("covered_partial_faces", [])}
    partial_pure_hits = {part["id"] for row in valid for part in row.get("covered_partial_faces", [])
                         if part["ownership"] >= .8}
    result = Counter(valid=len(valid), cube_faces=len(case["cube_faces"]), cube_hits=len(cube_hits))
    for fid, target in case["partial_faces"].items():
        shape = target["shape"]
        result[f"partial/{shape}/faces"] += 1
        result[f"partial/{shape}/coverage_hits"] += fid in partial_hits
        result[f"partial/{shape}/coverage_and_ownership_hits"] += fid in partial_pure_hits
    for row in valid:
        result["center/" + row["center_class"]] += 1
        if not row.get("unique_qualified") and row["center_class"] in {"parallel_other_depth", "background"}:
            result["unqualified_with_off_plane_or_background_center"] += 1
    return result


def summarize(rows):
    report = {}
    for panel in (*PANELS, "combined_development"):
        frame_rows = [row for row in rows if row["panel"] == panel or panel == "combined_development"]
        groups = sorted({group for row in frame_rows for group in row["cases"]})
        panel_report = dict(frames=len(frame_rows), families=len({row["family"] for row in frame_rows}),
                            layouts=len({row["layout"] for row in frame_rows}), anchors={})
        for group in groups:
            observed = [(row, row["cases"][group]) for row in frame_rows if group in row["cases"]]
            summary = dict(anchors=len(observed), families=len({row["family"] for row, _ in observed}),
                           layouts=len({row["layout"] for row, _ in observed}),
                           sites_without_coplanar_cube_neighbors=sum(not case["cube_faces"] for _, case in observed),
                           arms={})
            for arm in ("actual_face_as_unit", "unit_footprint_oracle"):
                summary["arms"][arm] = {}
                for label, top in [("all_slots", False), ("rgb_top16", True)]:
                    metrics = Counter()
                    for _, case in observed:
                        metrics.update(arm_metrics(case, arm, top))
                    summary["arms"][arm][label] = dict(metrics)
            panel_report["anchors"][group] = summary
        report[panel] = panel_report
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--manifests", type=Path, default=Path("datasets/camera-relative"))
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--prefix", type=int)
    args = parser.parse_args()
    start = perf_counter()
    (args.out / "proposals").mkdir(parents=True, exist_ok=False)
    rows = []
    for name, sha in PANELS.items():
        manifest = read(check(args.manifests / f"{name}.json", sha))
        for entry in manifest["frames"][:args.prefix]:
            row = evaluate(args.dataset, name, manifest, entry, args.out)
            rows.append(row)
            print(f"{name} {entry['id']} {len(row['cases'])} anchors", flush=True)
    write(args.out / "grades.json", rows)
    write(args.out / "summary.json", dict(panels=PANELS, prefix=args.prefix, offsets=OFFSETS, top=KEEP,
                                        device="CPU", seconds=perf_counter() - start,
                                        code_sha256={name: digest(Path(__file__).with_name(name)) for name in
                                                     ("run.py", "proposals.py", "measure.py", "mixed.py")},
                                        summary=summarize(rows)))


if __name__ == "__main__":
    main()
