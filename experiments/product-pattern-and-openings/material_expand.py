"""Test the immediately adjacent source-chart cells outside the stored witness list."""

import argparse
import gzip
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image
import torch

from material_track import OUT, check, crop_contexts, read, sample_chart_cells, write
from material_rank import PatternAtlas

from training.dataset import digest
from unrenderer.native import NativeReader, native_rgb


STEPS = ((1, 0), (0, 1), (-1, 0), (0, -1))
MIN_WITNESSES = 4
MIN_OBSERVED = .70


def trim_or_extend(packet):
    recorded = set()
    expanded = []
    for chart in packet["charts"]:
        seen = {(cell["u"], cell["v"]) for cell in chart["cells"]}
        accepted = {(cell["u"], cell["v"]) for cell in chart["cells"] if not cell.get("fallback")
                    and cell.get("observed_fraction", cell.get("mask_coverage", 1.)) >= MIN_OBSERVED}
        recorded.update((chart["id"], *uv) for uv in seen)
        if len(accepted) < MIN_WITNESSES:
            continue
        ring = {(a + u, b + v) for a, b in accepted for u, v in STEPS} - seen
        if ring:
            expanded.append(dict(chart, cells=[dict(u=u, v=v) for u, v in sorted(ring)]))
    return {"charts": expanded}, recorded


@torch.inference_mode()
def expand(args):
    start = perf_counter()
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    receipt_path = args.source / "source-receipt.json"
    receipt = read(receipt_path)
    if not receipt["complete"] or receipt["smoke_prefix"] is not None or receipt["label_access"]:
        raise ValueError("Use a complete fixed source-only material run before expansion")
    dataset = Path(receipt["paths"]["root"])
    charts = Path(receipt["paths"]["charts"])
    checkpoint = Path(receipt["paths"]["checkpoint"])
    check(checkpoint, receipt["checkpoint_sha256"])
    saved = torch.load(checkpoint, weights_only=True, map_location="cpu")
    vocabulary = saved["materials"]
    model = NativeReader(len(vocabulary), saved.get("coordinate_sizes")).eval()
    model.load_state_dict(saved["weights"])
    atlas = PatternAtlas(Path(receipt["paths"]["atlas"]), vocabulary)
    if receipt["atlas"] != atlas.base.receipt or receipt["atlas_assets"] != atlas.assets:
        raise ValueError("Expanded crops must use the exact original atlas and sprite indices")

    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / "source").mkdir()
    rows = []
    for entry in receipt["frames"]:
        frame_start = perf_counter()
        name = entry["id"]
        rank_path = args.source / "source" / f"{name}.json.gz"
        check(rank_path, entry["source_rankings_sha256"])
        with gzip.open(rank_path, "rt", encoding="utf-8") as stream:
            records = [json.loads(line) for line in stream]
        npz_path = args.source / "source" / f"{name}.npz"
        check(npz_path, entry["sample_coordinates_sha256"])
        with np.load(npz_path, allow_pickle=False) as npz:
            xy, quad = npz["xy"], npz["quad"]
        uncovered = [i for i, record in enumerate(records) if "chart" not in record]
        rgb_path = dataset / "frames" / name / "rgb.png"
        check(rgb_path, entry["rgb_sha256"])
        with Image.open(rgb_path) as photo:
            rgb = np.asarray(photo.convert("RGB"), dtype=np.float32) / 255
        chart_path = charts / name / "charts.json"
        check(chart_path, entry["chart_sha256"])
        packet, recorded = trim_or_extend(read(chart_path))
        surface_path = charts / name / "source-handoff" / "surfaces.json"
        check(surface_path, entry["surface_sha256"])
        surfaces = {plane["id"]: plane["support"] for plane in read(surface_path)["planes"]}
        field = charts / f"{name}.npz"
        check(field, entry["fields_sha256"])
        with np.load(field, allow_pickle=False) as arrays:
            normals = arrays["normal"]

        keys, candidates = sample_chart_cells(packet, surfaces, rgb, [records[i] for i in uncovered], normals)
        predictions = model(native_rgb(rgb_path)[None])[0][0].softmax(0)[1:].permute(1, 2, 0).contiguous().numpy()
        memo = {}
        added = 0
        for index, key in zip(uncovered, keys, strict=True):
            if key is None:
                continue
            if key in recorded or "chart" in records[index]:
                raise ValueError("New ring may only fill original abstentions outside recorded chart cells")
            candidate = candidates[key]
            if key not in memo:
                memo[key] = crop_contexts(candidate, rgb, atlas, predictions, vocabulary, verify=not memo)
            xy[index], quad[index] = candidate[0], candidate[2]
            records[index]["chart"] = dict(id=key[0], uv=key[1:], min_side=candidate[3], expanded=True,
                                           **memo[key])
            added += 1

        material = args.out / "source" / f"{name}.json.gz"
        with gzip.open(material, "wt", encoding="utf-8", newline="\n", compresslevel=3) as stream:
            for record in records:
                stream.write(json.dumps(record, separators=(",", ":"), allow_nan=False) + "\n")
        samples = args.out / "source" / f"{name}.npz"
        np.savez_compressed(samples, xy=xy, quad=quad)
        updated = dict(entry, chart_covered=entry["chart_covered"] + added, expanded_covered=added,
                       unique_chart_cells=entry["unique_chart_cells"] + len(memo),
                       source_rankings_sha256=digest(material), sample_coordinates_sha256=digest(samples),
                       seconds=perf_counter() - frame_start)
        rows.append(updated)
        print(f"{len(rows)}/{receipt['frame_count']} {name}: {added} covered by one-ring expansion", flush=True)
    code = dict(receipt["code_sha256"], **{Path(__file__).name: digest(Path(__file__))})
    if any(digest(Path(__file__).with_name(file)) != expected for file, expected in code.items()):
        raise ValueError("Expanded matcher source must replay the original ranked matcher")
    write(args.out / "source-receipt.json", dict(
        receipt, code_sha256=code, parent_source_receipt_sha256=digest(receipt_path), frames=rows,
        settings=dict(receipt["settings"], expansion="Extend one four-connected cell outside archived list, from four or more nonfallback cells with coverage >= 0.70. Original accepted cases remain unchanged."),
        expanded_covered=sum(row["expanded_covered"] for row in rows),
        chart_covered=sum(row["chart_covered"] for row in rows), elapsed_seconds=perf_counter() - start))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=OUT)
    parser.add_argument("--out", type=Path, default=OUT.with_name("material-expanded"))
    parser.add_argument("--threads", type=int, default=1)
    expand(parser.parse_args())


if __name__ == "__main__":
    main()
