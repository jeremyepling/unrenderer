"""Test vote selection with reference owner groups on the frozen 8,000-step tiny fit."""

import argparse
from collections import Counter
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import torch

from evaluation.calibrated_depth_pilot import check_hash, score_build
from evaluation.depth_prior_pilot import fixed_score, report_placement
from evaluation.depth_prior_vote_spread import decode_collapsed
from evaluation.position_support import SNAPSHOT_SHA256
from training.dataset import digest, frame
from training.train import owner_edges
from unrenderer.native import NativeReader, native_rgb
from unrenderer.predict import predict


CHECKPOINT_SHA256 = "4ed5dc2120fd1fd41ce4a4960d17ac68a5e46585134f05a5650f386bd0822e80"
ARCHIVE_SHA256 = "b843b11bc7f8fe5e182d078ab53214e0d571b3770479a862f91e3625e7ff6e9f"
ARMS = ("original_independent", "labeled_independent", "strongest_patch_per_owner", "joint_plurality_per_owner")
ALIGNMENTS = ("ordinary", "training_origin")


def select_votes(indices, points, ids, confidence):
    strongest = int(indices[confidence[indices].argmax()])
    counts = Counter()
    best_patch = {}
    for index in indices.tolist():
        key = (*points[index], int(ids[index]))
        counts[key] += 1
        if key not in best_patch or confidence[index] > confidence[best_patch[key]]:
            best_patch[key] = index
    plurality = min(counts, key=lambda key: (-counts[key], -confidence[best_patch[key]], best_patch[key]))
    return strongest, best_patch[plurality], len(counts)


def owner_selections(points, ids, confidence, known, owner_targets):
    source = ids > 0
    labeled = source & (known > 0)
    indices = np.flatnonzero(labeled)
    order = np.argsort(known[indices], kind="stable")
    groups, starts = np.unique(known[indices[order]], return_index=True)
    choices = {ARMS[0]: source, ARMS[1]: labeled, ARMS[2]: np.zeros_like(labeled), ARMS[3]: np.zeros_like(labeled)}
    headroom = Counter(known_owners=0, exact_xyz_available=0, exact_joint_available=0,
                       multiple_joint_options=0, selectors_disagree=0)
    for owner, group in zip(groups, np.split(indices[order], starts[1:]) if len(starts) else [], strict=True):
        strongest, plurality, distinct = select_votes(group, points, ids, confidence)
        for policy, winner in zip(ARMS[2:], (strongest, plurality), strict=True):
            choices[policy][winner] = True
        relative, material = owner_targets[owner]
        correct_xyz = (points[group] == relative).all(-1)
        headroom.update(known_owners=1, exact_xyz_available=int(correct_xyz.any()),
                        exact_joint_available=int((correct_xyz & (ids[group] == material)).any()),
                        multiple_joint_options=int(distinct > 1),
                        selectors_disagree=int(ids[strongest] != ids[plurality]
                                               or not np.array_equal(points[strongest], points[plurality])))
    return choices, dict(headroom)


@torch.inference_mode()
def run(args):
    start = perf_counter()
    torch.set_num_threads(1)
    check_hash(args.snapshot, SNAPSHOT_SHA256)
    check_hash(args.checkpoint, CHECKPOINT_SHA256)
    check_hash(args.archive, ARCHIVE_SHA256)
    data = json.loads(args.archive.read_text(encoding="utf-8"))
    original = next(row for row in data["checkpoints"] if row["sha256"] == CHECKPOINT_SHA256)
    if original["own_id"] != 711 or data["decoder"] != "independent":
        raise ValueError("Expected the archived 711 exact independent control")
    archived = {row["id"]: row for row in original["frames"]}
    entries = json.loads(args.snapshot.read_text(encoding="utf-8"))["frames"]
    if {entry["id"] for entry in entries} != archived.keys() or len(entries) != 4:
        raise ValueError("Expected the four exact train captures scored by the archive")
    saved = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if (saved["version"], saved["epochs"], saved["snapshot"]) != (3, 2000, SNAPSHOT_SHA256):
        raise ValueError("Expected the frozen 2,000-epoch integer-coordinate checkpoint")
    materials = saved["materials"]
    catalog = {name: index + 1 for index, name in enumerate(materials)}
    axes = saved["coordinate_sizes"]
    model = NativeReader(len(materials), axes).eval()
    model.load_state_dict(saved["weights"])
    frames = []
    for entry in entries:
        name = entry["id"]
        source = args.root / "frames" / name / "rgb.png"
        logits, xyz, _ = model(native_rgb(source)[None])
        conf, ids = (out.numpy() for out in logits[0].softmax(0).max(0))
        points = torch.stack([axis.argmax(0) for axis in xyz[0].split(axes, dim=0)], dim=-1).reshape(-1, 3).numpy()
        control = decode_collapsed(points, (ids > 0).ravel(), ids, conf, materials)
        if control != predict(source, args.checkpoint, decoder="independent"):
            raise ValueError(f"Raw vote decoder diverged from normal inference: {name}")

        # Source votes are frozen before first-hit labels name the diagnostic owner groups.
        _, owners, visible = frame(args.root, entry, "train")
        truth = {tuple(block["xyz_world"]): block["block_id"] for block in visible.values()}
        training_origin = np.asarray(list(truth)).min(0)
        known = owner_edges(owners, visible, tuple(saved["size"])).numpy().ravel()
        owner_targets = {block["id"]: (np.asarray(block["xyz_world"]) - training_origin, catalog[block["block_id"]])
                         for block in visible.values()}
        choices, headroom = owner_selections(points, ids.ravel(), conf.ravel(), known, owner_targets)
        scores, collisions = {}, {}
        for arm, selected in choices.items():
            build = control if arm == ARMS[0] else decode_collapsed(points, selected, ids, conf, materials)
            ordinary = score_build(entry, build, owners, visible)
            fixed = fixed_score(entry, build, owners, visible, truth, training_origin.tolist())
            scores[arm] = dict(ordinary=ordinary, training_origin=fixed)
            if arm == ARMS[0] and dict(ordinary, registration=list(ordinary["registration"])) != archived[name]:
                raise ValueError(f"Archived model control metrics diverge: {name}")
            site_counts = Counter(map(tuple, points[selected].tolist()))
            collisions[arm] = dict(proposals=int(selected.sum()), unique_xyz=len(site_counts),
                                   collision_sites=sum(count > 1 for count in site_counts.values()),
                                   proposals_discarded=int(selected.sum()) - len(site_counts),
                                   false_foreground_proposals=int((selected & (known == 0)).sum()))
        frames.append(dict(id=name, family=entry["family"], archive_match=True, scores=scores,
                           collisions=collisions, candidate_headroom=headroom))
        print(f"{name}: archived control and two reference-owner selectors scored", flush=True)
    collision_totals = {arm: sum_counters([row["collisions"][arm] for row in frames]) for arm in ARMS}
    return dict(
        scope="Reference-assisted vote selection on the four exact fitting images and fixed 8,000-update checkpoint.",
        grouping="Provide true first-hit owners only for source-predicted foreground. All reference grouping arms "
                 "exclude source foreground on label-background. The labeled independent arm isolates that exclusion. "
                 "Select highest source confidence or the most common rounded XYZ and predicted ID pair within "
                 "each group. Break ties by the best supporting confidence and then row-major patch order. "
                 "The unchanged independent coordinate collision rule chooses the final winner.",
        scoring="Ordinary uses one integer translation per build. Training-origin uses each label target's "
                "fixed per-axis minimum visible XYZ. The candidate bound counts owners with any exact candidate "
                "at that origin before selection or collisions. No reference coordinates or IDs replace predictions.",
        snapshot_sha256=SNAPSHOT_SHA256, checkpoint_sha256=CHECKPOINT_SHA256, archive_sha256=ARCHIVE_SHA256,
        evaluator_sha256=digest(Path(__file__)), frames=frames, collisions=collision_totals,
        candidate_headroom=sum_counters([row["candidate_headroom"] for row in frames]),
        arms={arm: {align: report_placement([row["scores"][arm][align] for row in frames]) for align in ALIGNMENTS}
              for arm in ARMS}, elapsed_seconds=perf_counter() - start,
    )


def sum_counters(rows):
    total = Counter()
    for row in rows:
        total.update(row)
    return dict(total)


def self_test():
    points = np.array([[1, 1, 1], [0, 0, 0], [0, 0, 0], [0, 0, 0], [9, 0, 0]])
    ids = np.array([2, 1, 1, 2, 1])
    confidence = np.array([.99, .30, .45, .95, .60])
    assert select_votes(np.arange(4), points, ids, confidence) == (0, 2, 3)
    assert select_votes(np.array([1, 3]), points, ids, confidence) == (3, 3, 2)
    kept, headroom = owner_selections(points, ids, confidence, np.array([1, 1, 1, 1, 0]), {1: ((0, 0, 0), 1)})
    assert kept[ARMS[0]][4] and not any(kept[arm][4] for arm in ARMS[1:])
    assert np.flatnonzero(kept[ARMS[3]]).tolist() == [2] and headroom["exact_joint_available"] == 1


def main():
    if sys.argv[1:] == ["--self-test"]:
        self_test()
        print("Synthetic joint plurality, confidence tie, background control and exact candidate bound passed")
        return
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    for name, default in (("snapshot", "datasets/pilot-01/tiny-train.json"),
                          ("checkpoint", "runs/front100-ruler/gpu-long/integer/reader.pt"),
                          ("archive", "runs/front100-ruler/gpu-long/score/scores.json")):
        parser.add_argument("--" + name, type=Path, default=Path(default))
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Use a fresh private owner-aggregation receipt path")
    result = run(args)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
