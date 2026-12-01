"""Compare the chart producer's own archived material label on its selected source cells."""

import argparse
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path

from material_grade import record_counts
from material_track import OUT, check, read, write

from evaluation.training_report import trace
from training.dataset import digest, frame


def predictions(run, source, entry):
    name = entry["id"]
    chart_path = Path(source["paths"]["charts"]) / name / "charts.json"
    check(chart_path, entry["chart_sha256"])
    charts = {chart["id"]: chart for chart in read(chart_path)["charts"]}
    values = {(chart["id"], cell["u"], cell["v"]): cell
              for chart in charts.values() for cell in chart["cells"]}
    source_path = run / "source" / (name + ".json.gz")
    check(source_path, entry["source_rankings_sha256"])
    with gzip.open(source_path, "rt", encoding="utf-8") as inputs:
        for i, line in enumerate(inputs):
            record = json.loads(line)
            chart = record.get("chart")
            if not chart:
                continue
            chart_id = chart["id"]
            old = values[chart_id, *chart["uv"]]
            material = old.get("block_id")
            if material is not None and ":" not in material:
                material = "minecraft:" + material
            new = chart["full"]["matches"]["closed"]
            yield dict(index=i, xyz=record["xyz"], evidence_xy=record["evidence_xy"],
                       method=charts[chart_id]["method"], archived=material, archived_fallback=old.get("fallback", False),
                       options=dict(learned=record["learned"], legacy_rgb=record["legacy"]["rgb_closed"],
                                    archived=[material] if material else record["learned"],
                                    rgb=new["rgb_common"]["top"], pattern=new["pattern"]["top"],
                                    combo=new["pattern_then_chroma"]["top"]))


def source(args, frozen):
    args.out.mkdir(parents=True, exist_ok=False)
    rows = []
    for entry in frozen["frames"]:
        path = args.out / (entry["id"] + ".json")
        ranks = list(predictions(args.run, frozen, entry))
        if len(ranks) != entry["chart_covered"]:
            raise ValueError("Archived comparator changed the frozen chart subset")
        write(path, ranks)
        rows.append(dict(id=entry["id"], prediction_sha256=digest(path), chart_covered=len(ranks),
                         archived_unnamed=sum(row["archived"] is None for row in ranks)))
    write(args.out / "receipt.json", dict(label_access=False, input_sha256=digest(args.run / "source-receipt.json"),
          code_sha256=digest(Path(__file__)), frames=rows,
          policy="Archive chart cell block_id from the same source cell. Interpret unnamespaced IDs as minecraft, and fallback to saved learned for blank."))


def grade(args, frozen):
    receipt = args.out / "receipt.json"
    evidence = read(receipt)
    if evidence["label_access"]:
        raise ValueError("Require completed label-free source archive predictions")
    check(args.run / "source-receipt.json", evidence["input_sha256"])
    payload = args.run / "scores.json"
    baseline = {row["id"]: row for row in read(payload)["frames"]}
    panel = Path(frozen["paths"]["panel"])
    check(panel, frozen["panel_sha256"])
    entries = {row["id"]: row for row in read(panel)["frames"]}
    checks = {row["id"]: row for row in frozen["frames"]}
    main = defaultdict(Counter)
    frame_rows = []
    for row in evidence["frames"]:
        name = row["id"]
        path = args.out / (name + ".json")
        check(path, row["prediction_sha256"])
        ranked = read(path)
        entry = entries[name]
        _, owners, visible = frame(Path(frozen["paths"]["root"]), entry, entry["split"])
        bp = Path(frozen["paths"]["builds"]) / (name + ".json")
        check(bp, checks[name]["adjacency_build_sha256"])
        traced = list(trace(read(bp), owners, visible, baseline[name]["registration"]).items())
        truth = {tuple(block["xyz_world"]): block["block_id"] for block in visible.values()}
        counts = defaultdict(Counter)
        for meta in ranked:
            xyz, (owned, _) = traced[meta["index"]]
            expected = truth.get(xyz)
            if expected is None:
                continue
            names = ["coordinate", "coordinate/" + meta["method"]]
            if owned:
                names += ["owned", "owned/" + meta["method"]]
            if owned and meta["archived_fallback"]:
                names += ["owned/archived_fallback"]
            for section in names:
                record_counts(counts[section], expected, meta["options"], "archived")
        for name_section, section_values in counts.items():
            main["all/" + name_section].update(section_values)
            if not baseline[name]["fit_family_overlap"]:
                main["fit_disjoint/" + name_section].update(section_values)
        frame_rows.append(dict(id=name, counts=counts))
    write(args.out / "scores.json", dict(archived_material_predictions_sha256=digest(receipt),
              reference_alignment_sha256=digest(payload), totals=main, frames=frame_rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("source", "grade"))
    parser.add_argument("--run", type=Path, default=OUT)
    parser.add_argument("--out", type=Path, default=OUT.with_name("material-archived-chart-control"))
    args = parser.parse_args()
    frozen = read(args.run / "source-receipt.json")
    if not frozen["complete"] or frozen["label_access"]:
        raise ValueError("Expected the complete frozen chart material reference")
    (source if args.action == "source" else grade)(args, frozen)


if __name__ == "__main__":
    main()
