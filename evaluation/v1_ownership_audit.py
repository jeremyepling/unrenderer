"""Score archived source cell attribution on the shared translation-only benchmark."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

import training
from training.dataset import digest, frame


def analyze(root, development, legacy, runtime, replay):
    sys.dont_write_bytecode = True
    for path in (runtime/"onnxruntime-1.23.2", runtime/"opencv-4.12.0.88", legacy):
        sys.path.insert(0, str(path))
    training.__path__.append(str(legacy/"training"))
    from benchmark.mobile_surface_evidence import export_support, parent
    from benchmark.front100_grid_match_provenance import audit_cells, attribution

    scores_path = replay/"scores.json"
    scores = json.loads(scores_path.read_text())
    if scores["development_sha256"] != digest(development):
        raise ValueError("V1 score snapshot differs")
    entries = {entry["id"]: entry for entry in json.loads(development.read_text())["frames"]}
    rows = []
    for prior in scores["frames"]:
        entry = entries[prior["id"]]
        rgb, owners, visible = frame(root, entry, "train")
        folder = replay/entry["id"]/"build"
        if digest(rgb) != prior["rgb_sha256"] or digest(folder/"reconstruction.zip") != prior["pack_sha256"]:
            raise ValueError("V1 RGB or pack has changed")
        assembly = json.loads((folder/"assembly.json").read_text())
        charts = json.loads((folder/"oriented-charts.json").read_text())["charts"]
        surfaces = {parent(chart["id"]): dict(exports={}, decisions=[]) for chart in charts}
        export_support(surfaces, charts, "v1", dict(assembly, folder=folder))
        cells = [cell for surface in surfaces.values()
                 for cell in surface["exports"]["v1"]["cells"]]
        labels = json.loads((rgb.parent/"labels.json").read_text())
        faces = {face["id"]: face for face in labels["faces"]}
        blocks = {block["id"]: block for block in labels["blocks"]}
        audit, _ = audit_cells(cells, owners, faces, blocks)
        registered = {tuple(a+b for a, b in zip(c["xyz"], prior["registration"])): c for c in cells}
        truth = {tuple(block["xyz_world"]): block["block_id"] for block in visible.values()}
        positions = truth.keys() & registered.keys()
        typed = {p for p in positions if registered[p]["block"] == truth[p]}
        if (len(positions), len(typed)) != (prior["correct"], prior["correct_id"]):
            raise ValueError("V1 displayed scores differ from pack replay")

        def same_center(position):
            quad = np.asarray(registered[position]["quad"])
            # Intersect diagonals to recover the projective centre of the chart cell.
            points = np.c_[quad, np.ones(4)]
            center = np.cross(np.cross(points[0], points[2]), np.cross(points[1], points[3]))
            if abs(center[2]) < 1e-12:
                return False
            x, y = np.floor(center[:2] / center[2]).astype(int)
            if x < 0 or y < 0 or x >= owners.shape[1] or y >= owners.shape[0]:
                return False
            block = visible.get(int(owners[y, x]))
            return block is not None and tuple(block["xyz_world"]) == position

        centered = {p for p in positions if same_center(p)}
        rows.append(dict(id=entry["id"], family=entry["family"], correct=len(positions),
                         correct_id=len(typed), own_center=len(centered),
                         own_center_id=len(centered & typed),
                         majority_audit=attribution(positions, registered, audit, faces, blocks)["categories"],
                         majority_typed_audit=attribution(typed, registered, audit, faces, blocks)["categories"]))
    return dict(development_sha256=digest(development), v1_scores_sha256=digest(scores_path),
                scope="V1 charts use projective center and native ownership. Native readers use their own winning patch.",
                frames=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "development", "legacy", "runtime", "replay", "out"):
        parser.add_argument("--"+name, type=lambda path: Path(path).resolve(), required=True)
    args = parser.parse_args()
    result = analyze(args.root, args.development, args.legacy, args.runtime, args.replay)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as output:
        json.dump(result, output, indent=2)
        output.write("\n")
