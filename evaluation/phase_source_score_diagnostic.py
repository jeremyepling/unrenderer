"""Compare source ray-support scores with the held-out outcomes of fixed phase choices."""

import argparse
import json
from pathlib import Path

import numpy as np

from evaluation.pretrained_normal_audit import auc
from training.dataset import digest


REQUIRED_COUNTS = ("correct", "correct_id", "own")


def compare(source, reference, min_gain):
    if (source["incumbent_build_sha256"] != reference["original_build_sha256"]
            or source["registration"] != reference["registration"]):
        raise ValueError(f"Phase geometries do not match for {source['id']}")
    source_scores = {tuple(row["offset_thirds"]): row["weighted_hit_fraction"] for row in source["candidates"]}
    outcomes = {tuple(row["offset_thirds"]): row for row in reference["candidates"]}
    if source_scores.keys() != outcomes.keys():
        raise ValueError(f"Phase bank differs for {source['id']}")
    zero = (0, 0, 0)
    baseline = outcomes[zero]
    selected = tuple(source["chosen_offset_thirds"])
    alternatives = [offset for offset in outcomes if offset != zero]
    positive = {offset for offset in alternatives if outcomes[offset]["own_id"] > baseline["own_id"]}
    safe_positive = {offset for offset in positive if outcomes[offset]["extras"] <= baseline["extras"]
                     and all(outcomes[offset][key] >= baseline[key] for key in REQUIRED_COUNTS)}

    def report(target):
        return dict(beneficial=len(target), above_switch_threshold=sum(
            source_scores[offset] - source_scores[zero] >= min_gain for offset in target),
            selected=selected in target,
            auc=auc(np.array([source_scores[offset] for offset in alternatives if offset in target]),
                    np.array([source_scores[offset] for offset in alternatives if offset not in target])))

    return dict(id=source["id"], family=source["family"], alternate_count=len(alternatives),
                switched=selected != zero, own_id_gain=outcomes[selected]["own_id"] - baseline["own_id"],
                any_exact_id_gain=report(positive), count_preserving_exact_id_gain=report(safe_positive))


def analyze(source_path, reference_path):
    source = json.loads(source_path.read_text(encoding="utf-8"))
    reference = json.loads(reference_path.read_text(encoding="utf-8"))
    folds = {}
    for name, fold in source["folds"].items():
        labels = {row["id"]: row for row in reference["folds"][name]["frames"]}
        rows = [compare(row, labels[row["id"]], source["minimum_support_gain"]) for row in fold["frames"]]
        if {row["id"] for row in rows} != labels.keys():
            raise ValueError(f"Different source and reference frames in {name}")
        summary = {}
        for outcome in ("any_exact_id_gain", "count_preserving_exact_id_gain"):
            decisions = [row[outcome] for row in rows]
            aucs = [decision["auc"] for decision in decisions if decision["auc"] is not None]
            summary[outcome] = dict(frames_with_comparison=len(aucs), mean_within_frame_auc=float(np.mean(aucs))
                                    if aucs else None, beneficial=sum(row["beneficial"] for row in decisions),
                                    above_switch_threshold=sum(row["above_switch_threshold"] for row in decisions),
                                    selected_frames=sum(row["selected"] for row in decisions))
        folds[name] = dict(switches=sum(row["switched"] for row in rows), summary=summary, frames=rows)
    return dict(scope="Reference-scored discrimination among nonzero phase alternatives within each image. "
                      "Candidates are fixed and no source parameter is adjusted. The aggregate AUC is an "
                      "unweighted mean over frames with positive and negative candidates.",
                source_sha256=digest(source_path), phase_headroom_sha256=digest(reference_path),
                evaluator_sha256=digest(Path(__file__)), folds=folds)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("source", "reference", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    contents = json.dumps(analyze(args.source, args.reference), indent=2, allow_nan=False)
    with args.out.open("x", encoding="utf-8") as output:
        output.write(contents + "\n")


if __name__ == "__main__":
    main()
