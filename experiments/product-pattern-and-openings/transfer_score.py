"""Generate angled camera and adjacency controls before opening labels."""
import argparse
import json
from pathlib import Path
import sys
from time import perf_counter

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "product-neighbor-filter"))
from neighbor_filter import filtered_builds, load_source_model, replay, serialize
from evaluation.calibrated_depth_pilot import score_build
from evaluation.depth_prior_pilot import fixed_score
from evaluation.native_scale_score import stage
from evaluation.texture_metric_scale import read
from training.dataset import digest, frame


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "transfer", "camera-run"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    start = perf_counter()
    torch.set_num_threads(1)
    snapshot = args.transfer / "panel.json"
    cache = args.transfer / "charts"
    plan = read(snapshot)["frames"]
    cached = read(cache / "receipt.json")
    if not cached["complete"] or cached["snapshot_sha256"] != digest(snapshot):
        raise ValueError("Invalid angled cache receipt")
    by_id = {row["id"]: row for row in cached["frames"]}
    if by_id.keys() != {e["id"] for e in plan}:
        raise ValueError("Angled cache is incomplete")
    target = args.transfer / "builds"
    target.mkdir(exist_ok=True)
    frozen = load_source_model(args.camera_run)
    cases = []
    with torch.inference_mode():
        for entry in plan:
            name = entry["id"]
            rgb = args.root / "frames" / name / "rgb.png"
            full = stage(args.root, entry, cache, by_id[name], frozen)
            parent, *source, chart = replay(rgb, entry["files"]["rgb.png"], by_id[name], cache, frozen)
            if serialize(parent) != serialize(full["builds"]["wide_multiplier"]):
                raise ValueError(f"Source staging disagrees on {name}")
            outputs, _, _, _ = filtered_builds(parent, *source, rgb)
            builds = dict(affine=full["builds"]["wide_affine"], multiplier=parent,
                          adjacency=outputs["adjacency"][0], local_face=outputs["local_face"][0])
            for arm, build in builds.items():
                folder = target / arm
                folder.mkdir(exist_ok=True)
                path = folder / (name + ".json")
                encoded = serialize(build)
                if path.exists():
                    if path.read_bytes() != encoded:
                        raise ValueError(f"Existing staged transfer build changed on {name}/{arm}")
                else:
                    path.write_bytes(encoded)
            cases.append((entry, chart, builds))
    rows = []
    for entry, chart, builds in cases:
        _, owners, visible = frame(args.root, entry, entry["split"])
        truth = {tuple(b["xyz_world"]): b["block_id"] for b in visible.values()}
        parent = score_build(entry, builds["multiplier"], owners, visible)
        row = dict(id=entry["id"], paired_frontal_id=entry.get("paired_frontal_id"), family=entry["family"],
                   visible=len(truth), ruler=chart, multiplier=parent,
                   affine=score_build(entry, builds["affine"], owners, visible))
        for arm in ("adjacency", "local_face"):
            row[arm] = fixed_score(entry, builds[arm], owners, visible, truth, parent["registration"])
        rows.append(row)
    metrics = ("correct", "correct_id", "extras", "own", "own_id", "missing")
    totals = {arm: {k: sum(row[arm][k] for row in rows) for k in metrics}
              for arm in ("affine", "multiplier", "adjacency", "local_face")}
    result = dict(panel_sha256=digest(snapshot), cache_sha256=digest(cache / "receipt.json"),
                  code_sha256=digest(Path(__file__)), device="CPU",
                  registration="Affine and multiplier have one shift each. Both filters reuse the multiplier shift.",
                  seconds=perf_counter() - start, visible=sum(row["visible"] for row in rows),
                  totals=totals, frames=rows)
    (args.transfer / "scores.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(totals, indent=2), flush=True)


if __name__ == "__main__":
    main()
