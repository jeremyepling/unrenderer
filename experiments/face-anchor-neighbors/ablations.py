"""Explore fixed depth-only and normal-only orderings of previously saved scores."""

import argparse
from collections import Counter
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np

import transfer
import verify_neighbors as verifier
from measure import align, reference_neighbors
from run import check, read, write
from training.dataset import digest


PANELS = ("original_exact", "transfer_source")
ARMS = (*verifier.ARMS, "depth_only", "normal_only")
BUDGETS = verifier.BUDGETS


def verifier_inputs(args):
    receipt = read(args.verifier / "source-receipt.json")
    if receipt["phase_label_access"] or receipt["code_sha256"] != verifier.code_hashes():
        raise ValueError("Expected the unchanged verifier source receipt")
    return receipt


def scores(args, panel):
    if panel == "original_exact":
        receipt = verifier_inputs(args)
        for entry in receipt["frames"]:
            name = entry["id"]
            frozen = None
            if entry["availability"] == "scored":
                path = args.verifier / "source" / f"{name}.json"
                frozen = read(check(path, entry["artifact_sha256"]))
            yield name, entry, frozen, frozen
    else:
        manifest, receipt = transfer.frozen_source(SimpleNamespace(out=args.transfer))
        for row in manifest["frames"][:receipt["smoke_prefix"]]:
            entry = row["entry"]
            name = entry["id"]
            frozen = read(check(transfer.artifact(args.transfer, "source", name), receipt["artifacts"][name]))
            yield name, entry, frozen.get("ranking"), frozen


def rank_packet(packet):
    if packet is None:
        return {arm: [] for arm in ARMS}
    eligible = [row for row in packet["candidates"] if row["status"] == "eligible"]
    return packet["ranking"] | {
        arm: [row["offset"] for row in sorted(eligible, key=lambda row: row[key])]
        for arm, key in (("depth_only", "depth_error"), ("normal_only", "normal_loss"))
    }


def hashes(args):
    return {panel: digest(root / "source-receipt.json")
            for panel, root in zip(PANELS, (args.verifier, args.transfer), strict=True)}


def rank_phase(args):
    args.out.mkdir(parents=True, exist_ok=False)
    ranks = {panel: {name: rank_packet(packet) for name, _, packet, _ in scores(args, panel)}
             for panel in PANELS}
    write(args.out / "ranks.json", ranks)
    write(args.out / "source-receipt.json", dict(code_sha256=digest(Path(__file__)),
                                               ranking_sha256=digest(args.out / "ranks.json"),
                                               inputs=hashes(args), phase_label_access=False,
                                               components={"depth_only": "depth_error", "normal_only": "normal_loss"},
                                               budgets=BUDGETS))


def baseline_grades(args, panel, packets):
    if panel == "original_exact":
        grades = {row["id"]: row for row in read(check(args.oracle / "grades.json", verifier.GRADES_SHA))}
        for name, _, packet, _ in packets:
            if packet is None:
                yield name, None, set()
                continue
            grade = grades[name]
            missing = verifier.compare_source(packet, grade)
            novel = {row["face"] for row in grade["targets"] if not row["archived_owner"]}
            yield name, missing, novel
    else:
        for name, entry, packet, frozen in packets:
            if packet is None:
                yield name, None, set()
                continue
            owners, faces, blocks = transfer.truth(args.dataset, entry)
            _, anchor = transfer.anchor_reference(frozen, owners, faces, blocks)
            if anchor is None:
                yield name, None, set()
                continue
            aligned = align(np.asarray(anchor["corners_px"]), np.asarray(frozen["anchor_quad"]))
            targets = reference_neighbors(anchor, aligned, faces, blocks)
            archived = {int(owners[y, x]) for x, y in frozen["archived_evidence"]
                        if 0 <= x < owners.shape[1] and 0 <= y < owners.shape[0]}
            yield name, transfer.graded_candidates(packet, owners, anchor, targets, faces, blocks), set(
                targets.values()) - archived


def grade_phase(args):
    start = perf_counter()
    source_path = args.out / "source-receipt.json"
    source = read(source_path)
    if (source["phase_label_access"] or source["code_sha256"] != digest(Path(__file__))
            or source["inputs"] != hashes(args)):
        raise ValueError("Expected unchanged ranks with frozen score inputs")
    ranks = read(check(args.out / "ranks.json", source["ranking_sha256"]))
    panels = {}
    for panel in PANELS:
        counts = {arm: {budget: Counter() for budget in BUDGETS} for arm in ARMS}
        for name, grades, novel in baseline_grades(args, panel, scores(args, panel)):
            rankings = ranks[panel][name]
            shared = set(map(tuple, rankings["rgb_geometry"]))
            if any(len(rankings[arm]) != len(shared) or set(map(tuple, rankings[arm])) != shared for arm in ARMS):
                raise ValueError(f"Unmatched candidate rosters in {name}")
            for arm in ARMS:
                for budget in BUDGETS:
                    outcome = transfer.outcomes(
                        {"ranking": rankings}, grades, novel, arm, budget, budget)
                    counts[arm][budget].update(outcome)
        panels[panel] = dict(frames=len(ranks[panel]), fixed_budgets=counts)
    write(args.out / "summary.json", dict(
        exploratory_posthoc=True, run_id="face-anchor-neighbors/ablations-01", methodology=(
            "Rank existing component scores separately. Use the same eligible roster, fixed budget and grading."),
        panels=panels, source_receipt_sha256=digest(source_path), source_inputs=source["inputs"],
        ranks_sha256=source["ranking_sha256"], code_sha256=source["code_sha256"], seconds=perf_counter() - start))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("rank", "grade"))
    for name in ("verifier", "transfer", "out"):
        parser.add_argument("--" + name, required=True, type=Path)
    for name in ("dataset", "oracle"):
        parser.add_argument("--" + name, type=Path)
    args = parser.parse_args()
    if args.phase == "grade":
        if args.oracle is None or args.dataset is None:
            parser.error("grade requires --oracle and --dataset")
        grade_phase(args)
    else:
        rank_phase(args)


if __name__ == "__main__":
    main()
