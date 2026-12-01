"""Trace available, selected and pure complementary faces through the saved all-face runs."""

import argparse
from collections import Counter
import gzip
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image

from inventory import ALLOWED

PRIOR = Path(__file__).resolve().parent.parent / "product-pattern-and-openings"
sys.path.insert(0, str(PRIOR))
from material_track import CENTERS, LOCAL, MIN_GRID_COVERAGE, chart_support, check, inside, project, read


def crop_owners(chart, uv, supports, owners):
    xy0, support, scale = chart_support(chart, supports, owners.shape)
    points = CENTERS.copy()
    points[:, :2] += uv
    xy = project(np.asarray(chart["H"]), points)
    kept = inside(xy * scale, xy0, support)
    if kept.mean() < MIN_GRID_COVERAGE or kept[LOCAL].mean() < MIN_GRID_COVERAGE:
        raise ValueError("Saved chart cell no longer reproduces its source mask")
    x, y = np.floor(xy[kept]).astype(int).T
    valid = (x >= 0) & (x < owners.shape[1]) & (y >= 0) & (y < owners.shape[0])
    if not valid.all():
        raise ValueError("Saved accepted crop has invalid image positions")
    return owners[y, x]


def audit_frame(row, truth_blocks, input_paths, output_dir, registration):
    name = row["id"]
    count = Counter(available_blocks=len(truth_blocks),
                    available_faces=sum(len(item["faces"]) for item in truth_blocks))
    if not truth_blocks:
        return count
    metadata = {tuple(item["xyz_world"]): item for item in truth_blocks}
    source = output_dir / f"{name}.json.gz"
    check(source, row["predictions_sha256"])
    build_path = input_paths["builds"] / f"{name}.json"
    check(build_path, row["build_sha256"])
    build = read(build_path)
    with gzip.open(source, "rt", encoding="utf-8") as text:
        predicted = [json.loads(line) for line in text]
    if [row["xyz"] for row in predicted] != [row["xyz"] for row in build["blocks"]]:
        raise ValueError("Saved predictions and frozen coordinate order differ")
    with np.load(input_paths["root"] / "frames" / name / "labels.npz") as label:
        owners = label["face_id"]
    native_grid = np.asarray(Image.fromarray(owners.astype(np.int32)).resize(
        tuple(build["evidence_size"]), Image.Resampling.NEAREST))
    chart_dir = input_paths["charts"] / name
    charts = {chart["id"]: chart for chart in read(chart_dir / "charts.json")["charts"]}
    supports = {plane["id"]: plane["support"]
                for plane in read(chart_dir / "source-handoff/surfaces.json")["planes"]}
    for item in predicted:
        world = tuple(a + b for a, b in zip(item["xyz"], registration, strict=True))
        truth = metadata.get(world)
        if truth is None:
            continue
        count["placed_blocks"] += 1
        count["placed_faces"] += len(truth["faces"])
        count["at_least_one_crop"] += bool(item["faces"])
        count["at_least_two_crops"] += len(item["faces"]) >= 2
        expected = {face["id"]: face["sprite"] for face in truth["faces"]}
        owned, pure, correctly_named = set(), set(), set()
        for face in item["faces"]:
            x, y = face["point"]
            anchor = int(native_grid[y, x])
            if anchor not in expected:
                continue
            owned.add(anchor)
            chart, *uv = face["chart"]
            samples = crop_owners(charts[chart], uv, supports, owners)
            if (samples == anchor).mean() < .75:
                continue
            pure.add(anchor)
            if face["sprite"] == expected[anchor]:
                correctly_named.add(anchor)
        for stage, hits in (("owned", owned), ("pure", pure), ("pure_and_exact_sprite", correctly_named)):
            count[stage + "_faces"] += len(hits)
            count[stage + "_complementary_pairs"] += len({expected[hit] for hit in hits}) >= 2
    return count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("inventory", "out"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    args = parser.parse_args()
    protocol = read(PRIOR / "material-all-visible-faces-results.json")
    inventory = read(args.inventory / "inventory.json")
    with (args.inventory / "distinct-blocks.jsonl").open(encoding="utf-8") as stream:
        wanted = set()
        for panel in protocol["panels"].values():
            panel_dir = Path(panel["output"])
            wanted.update(row["id"] for row in read(panel_dir / "source-receipt.json")["frames"])
        available = {}
        for line in stream:
            row = json.loads(line)
            if row["frame"]["id"] in wanted:
                available[row["frame"]["id"]] = row["blocks"]
    results = {}
    for name, panel in protocol["panels"].items():
        output_dir = Path(panel["output"])
        check(output_dir / "source-receipt.json", panel["source_receipt_sha256"].lower())
        receipt = read(output_dir / "source-receipt.json")
        original = Path(panel["run"]) / "source-receipt.json"
        check(original, receipt["source_material_sha256"])
        original = read(original)
        paths = {name: Path(value) for name, value in original["paths"].items()}
        check(paths["root"] / "plan.json", inventory["plan_sha256"])
        check(paths["panel"], receipt["panel_sha256"])
        entries = {r["id"]: r for r in read(paths["panel"])["frames"]}
        if any(row["split"] not in ALLOWED for row in entries.values()):
            raise ValueError("Saved panel includes sealed frames")
        scores = Path(panel["reference"])
        check(output_dir / "scores.json", panel["scores_sha256"].lower())
        check(scores, read(output_dir / "scores.json")["reference_sha256"])
        references = {r["id"]: r for r in read(scores)["frames"]}
        counts = {}
        for row in receipt["frames"]:
            frame_id = row["id"]
            ref = references[frame_id]
            truth = available.get(frame_id, [])
            if truth:
                entry = entries[frame_id]
                for filename in ("labels.json", "labels.npz"):
                    check(paths["root"] / "frames" / frame_id / filename, entry["files"][filename])
            registration = ref.get("selectors", ref)[original["selector_arm"]]["registration"]
            counts[frame_id] = audit_frame(row, truth, paths, output_dir, registration)
        results[name] = dict(frame_count=len(counts), frames_with_available=sum(bool(c["available_blocks"])
                                                                                for c in counts.values()),
                             counts=sum(counts.values(), Counter()), frames=counts)
    args.out.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print({name: item["counts"] for name, item in results.items()})


if __name__ == "__main__":
    main()
