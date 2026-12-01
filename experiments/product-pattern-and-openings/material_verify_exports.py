"""Verify typed build readback at the exact saved alignments and report paired changes."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path

from material_export import POLICIES
from material_track import OUT, check, read, write

from evaluation.pretrained_lattice_phase import located_sets, preservation
from training.dataset import digest, frame


PAIRS = {
    "chart_combo_vs_learned": ("learned", "full_closed_pattern_then_chroma"),
    "chart_combo_vs_matched_rgb": ("full_closed_rgb_common", "full_closed_pattern_then_chroma"),
    "chart_combo_legacy_fallback_vs_always_legacy": ("legacy_rgb_closed", "full_pattern_then_chroma_else_legacy"),
    "chart_combo_legacy_fallback_vs_chart_rgb_legacy_fallback": (
        "full_rgb_common_else_legacy", "full_pattern_then_chroma_else_legacy"),
}


def verify(run, exported):
    base_receipt_path = run / "source-receipt.json"
    source = read(base_receipt_path)
    export_path = exported / "export-receipt.json"
    export = read(export_path)
    check(base_receipt_path, export["source_ranks_sha256"])
    score_path = run / "scores.json"
    score = read(score_path)
    check(base_receipt_path, score["source_receipt_sha256"])
    panel = Path(source["paths"]["panel"])
    check(panel, source["panel_sha256"])
    frames = {row["id"]: row for row in read(panel)["frames"]}
    scores = {row["id"]: row for row in score["frames"]}
    rows = []
    totals = defaultdict(lambda: defaultdict(lambda: defaultdict(Counter)))
    for row in export["frames"]:
        name = row["id"]
        expected = scores[name]
        shift = expected["registration"]
        _, owners, visible = frame(Path(source["paths"]["root"]), frames[name], frames[name]["split"])
        truth = {tuple(block["xyz_world"]): block["block_id"] for block in visible.values()}
        base = Path(source["paths"]["builds"]) / (name + ".json")
        check(base, row["frozen_build_sha256"])
        loci = {"learned": located_sets(read(base), owners, visible, truth, shift)}
        ordinary = loci["learned"]
        for arm in POLICIES:
            path = exported / arm / (name + ".json")
            check(path, row["arms"][arm]["sha256"])
            placed = located_sets(read(path), owners, visible, truth, shift)
            stable = ("correct", "own", "extras", "source_winners")
            if any(placed[key] != ordinary[key] for key in stable):
                raise ValueError(f"Material-only export changed placements or source pixels: {name}/{arm}")
            facts = [(len(placed["correct_id"]), expected["counts"]["coordinate"][arm + "/top1"]),
                     (len(placed["own_id"]), expected["counts"]["owned"].get(arm + "/top1", 0))]
            if any(a != b for a, b in facts):
                raise ValueError(f"Material-only decoded file does not match its frozen evaluation: {name}/{arm}")
            loci[arm] = placed
        pairs = {}
        for label, (before, after) in PAIRS.items():
            changed = preservation(loci[before], loci[after])
            pairs[label] = {kind: changed[kind] for kind in ("own_id", "correct_id")}
            for kind, statistics in pairs[label].items():
                totals["all"][label][kind].update(statistics)
                if not expected["fit_family_overlap"]:
                    totals["fit_disjoint"][label][kind].update(statistics)
        rows.append(dict(id=name, families=frames[name]["family"], paired=pairs))
    return dict(frozen_scores_sha256=digest(score_path), source_exports_sha256=digest(export_path),
                verification_code_sha256=digest(Path(__file__)), frames=rows, **totals)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=OUT)
    parser.add_argument("--exported", type=Path)
    args = parser.parse_args()
    exported = args.exported or args.run / "typed-builds"
    result = verify(args.run, exported)
    write(exported / "verified-fixed-placements.json", result)
    print(result["all"], flush=True)


if __name__ == "__main__":
    main()
