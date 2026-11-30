"""Compare RGB grouping and voxel pooling with reference owner groups at 8,000 updates."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import torch

from evaluation.calibrated_depth_pilot import check_hash, score_build
from evaluation.depth_prior_pilot import fixed_score
from evaluation.depth_prior_vote_spread import decode_collapsed
from evaluation.pilot_fit_owner_aggregation import (
    CHECKPOINT_SHA256, SNAPSHOT_SHA256, select_votes, sum_counters,
)
from evaluation.training_report import summarize, trace
from training.dataset import digest, frame
from training.train import owner_edges
from unrenderer.group_votes import vote_components
from unrenderer.native import NativeReader, native_rgb
from unrenderer.predict import predict


ARCHIVE_SHA256 = "97470c0067f4df117d2b88a5eab13cf1d5ae6b71b8c04746e705c6c30719cbe4"
SEED_SIZE = 3
HALO_SUPPORT = 2
MIN_JOINT_SUPPORT = 2
AFFINITY_THRESHOLDS = (2, 4, 6, 8)
NEIGHBORS = [(dy, dx) for dy in range(-1, 2) for dx in range(-1, 2) if dy or dx]
POLICIES = {
    "independent": "Archived highest-confidence evidence per occupied coordinate.",
    "labeled_independent": "Independent with false foreground removed by labels (reference only).",
    "voxel_pool": "Global exact-XYZ buckets, with modal ID and unchanged coordinate support.",
    "affinity": "Existing nonnegative learned-affinity connected components.",
    "affinity_xyz": "Existing affinity components with neighboring XYZ difference at most one per axis.",
    "local_anchor": "Connected exact-XYZ cores of at least 3 patches. A remaining patch can join a core "
                    "within one XYZ step if that core has a unique most frequent local anchor with at least "
                    "two supporting core patches in its 8-neighborhood. Other patches keep their exact-XYZ "
                    "component, minus absorbed members. Halos never propagate.",
    "local_anchor_abstain": "Local anchors with groups dropped when the winning exact XYZ and ID has one vote.",
    "reference_owner": "True first-hit owner per predicted foreground patch; false foreground excluded (reference only).",
}


def buckets(indices, keys):
    groups = defaultdict(list)
    for index, key in zip(indices.tolist(), keys, strict=True):
        groups[key].append(index)
    return [np.asarray(group) for group in groups.values()]


def flat_components(ids, xyz, affinity, *, limit_position_step=False):
    return [np.ravel_multi_index(np.asarray(group).T, ids.shape) for group in
            vote_components(ids, xyz, affinity, limit_position_step=limit_position_step)]


def local_anchor_groups(ids, xyz):
    exact = np.full((2, *ids.shape), -1, dtype=np.int8)
    exact[0, :, :-1] = np.where((xyz[:, 1:] == xyz[:, :-1]).all(-1), 1, -1)
    exact[1, :-1, :] = np.where((xyz[1:, :] == xyz[:-1, :]).all(-1), 1, -1)
    islands = flat_components(ids, xyz, exact)
    cores = np.full(ids.size, -1, dtype=int)
    assignments = np.full(ids.size, -1, dtype=int)
    anchors = []
    flat_xyz = xyz.reshape(-1, 3)
    for group_id, group in enumerate(islands):
        assignments[group] = group_id
        anchors.append(flat_xyz[group[0]].tolist())
        if len(group) >= SEED_SIZE:
            cores[group] = group_id
    height, width = ids.shape
    foreground = np.flatnonzero(ids)
    for index in foreground[cores[foreground] < 0].tolist():
        y, x = divmod(index, width)
        nearby = Counter(cores[(y + dy) * width + x + dx] for dy, dx in NEIGHBORS
                         if 0 <= y + dy < height and 0 <= x + dx < width)
        nearby.pop(-1, None)
        point = flat_xyz[index].tolist()
        matches = sorted((count, group_id) for group_id, count in nearby.items()
                         if count >= HALO_SUPPORT and max(abs(a - b) for a, b in
                                                        zip(point, anchors[group_id], strict=True)) <= 1)
        if matches and (len(matches) == 1 or matches[-1][0] > matches[-2][0]):
            assignments[index] = matches[-1][1]
    return buckets(foreground, assignments[foreground])


def modal_groups(groups, points, ids, confidence, minimum=1):
    retained = np.zeros(len(ids), dtype=bool)
    for group in groups:
        _, winner, _ = select_votes(group, points, ids, confidence)
        support = ((points[group] == points[winner]).all(-1) & (ids[group] == ids[winner])).sum()
        if support >= minimum:
            retained[winner] = True
    return retained


def source_choices(ids, xyz, affinity, confidence):
    flat_ids = ids.ravel()
    points = xyz.reshape(-1, 3)
    foreground = np.flatnonzero(flat_ids)
    groups = {
        "voxel_pool": buckets(foreground, map(tuple, points[foreground].tolist())),
        "affinity": flat_components(ids, xyz, affinity),
        "affinity_xyz": flat_components(ids, xyz, affinity, limit_position_step=True),
        "local_anchor": local_anchor_groups(ids, xyz),
    }
    groups["local_anchor_abstain"] = groups["local_anchor"]
    choices = {"independent": flat_ids > 0}
    for name, grouping in groups.items():
        minimum = MIN_JOINT_SUPPORT if name == "local_anchor_abstain" else 1
        choices[name] = modal_groups(grouping, points, flat_ids, confidence.ravel(), minimum)
    return groups, choices


def grouping_errors(groups, known, selected, owner_material):
    stats = Counter(groups=0, false_merges=0, same_material_false_merges=0, groups_with_false_foreground=0,
                    foreground_patches=0, known_patches=0, minority_known_patches=0, pure_background_groups=0,
                    abstained_groups=0, abstained_patches=0, selected_label_background=0)
    owner_groups = Counter()
    for group in groups:
        members = known[group].tolist()
        owners = Counter(members)
        background = owners.pop(0, 0)
        owner_groups.update(owners.keys())
        abstained = not selected[group].any()
        matches = len(group) - background
        materials = {owner_material[owner] for owner in owners}
        stats.update(groups=1, false_merges=int(len(owners) > 1),
                     same_material_false_merges=int(len(materials) < len(owners)),
                     groups_with_false_foreground=int(background > 0), foreground_patches=len(group),
                     known_patches=matches, minority_known_patches=matches - max(owners.values(), default=0),
                     pure_background_groups=int(not owners), abstained_groups=int(abstained),
                     abstained_patches=len(group) * abstained)
    stats.update(sampled_owners=len(owner_groups), split_owners=sum(n > 1 for n in owner_groups.values()),
                 excess_owner_groups=sum(n - 1 for n in owner_groups.values()),
                 selected_label_background=int((selected & (known == 0)).sum()))
    return dict(stats)


def edge_errors(ids, affinity, known, owner_material):
    counts = Counter()
    owners = known.reshape(ids.shape)
    materials = np.array([owner_material.get(owner, "") for owner in known]).reshape(ids.shape)
    for logits, left_id, right_id, left, right, left_mat, right_mat in (
        (affinity[0, :, :-1], ids[:, :-1], ids[:, 1:], owners[:, :-1], owners[:, 1:],
         materials[:, :-1], materials[:, 1:]),
        (affinity[1, :-1, :], ids[:-1, :], ids[1:, :], owners[:-1, :], owners[1:, :],
         materials[:-1, :], materials[1:, :]),
    ):
        both = (left_id > 0) & (right_id > 0) & (left > 0) & (right > 0)
        same = both & (left == right)
        diff = both & (left != right)
        same_material = diff & (left_mat == right_mat)
        accepts = logits >= 0
        counts.update(same_owner_edges=int(same.sum()), same_owner_accepted=int((same & accepts).sum()),
                      cross_owner_edges=int(diff.sum()), cross_owner_accepted=int((diff & accepts).sum()),
                      same_material_cross_owner_edges=int(same_material.sum()),
                      same_material_cross_owner_accepted=int((same_material & accepts).sum()))
    return dict(counts)


def threshold_replays(ids, xyz, affinity, confidence, materials):
    replays = {}
    for threshold in AFFINITY_THRESHOLDS:
        logits = affinity - threshold
        groups = flat_components(ids, xyz, logits)
        points = xyz.reshape(-1, 3)
        retained = modal_groups(groups, points, ids.ravel(), confidence.ravel())
        replays[threshold] = (logits, len(groups), decode_collapsed(points, retained, ids, confidence, materials))
    return replays


def placement_sets(build, owners, visible, truth, origin):
    traced = trace(build, owners, visible, origin)
    positions = traced.keys() & truth.keys()
    own = {point for point in positions if traced[point][0]}
    return dict(positions=positions, extras=traced.keys() - truth.keys(), own=own,
                own_id={point for point in own if traced[point][1] == truth[point]})


def changes(before, after):
    return {measure: dict(gained=len(after[measure] - old), lost=len(old - after[measure]),
                          preserved=len(old & after[measure])) for measure, old in before.items()}


def rollup(frames):
    return {name: dict(
        ordinary=summarize([row["arms"][name]["ordinary"] for row in frames]),
        training_origin=summarize([row["arms"][name]["training_origin"] for row in frames]),
        versus_independent={measure: sum_counters([row["arms"][name]["versus_independent"][measure]
                                                 for row in frames])
                            for measure in ("positions", "extras", "own", "own_id")},
        grouping=sum_counters([row["arms"][name].get("grouping", {}) for row in frames]),
    ) for name in POLICIES}


@torch.inference_mode()
def run(args):
    start = perf_counter()
    torch.set_num_threads(1)
    hashes = {key: check_hash(getattr(args, key), expected) for key, expected in (
        ("snapshot", SNAPSHOT_SHA256), ("checkpoint", CHECKPOINT_SHA256), ("archive", ARCHIVE_SHA256))}
    archived = {row["id"]: row["scores"] for row in json.loads(args.archive.read_text(encoding="utf-8"))["frames"]}
    entries = json.loads(args.snapshot.read_text(encoding="utf-8"))["frames"]
    if len(entries) != 4 or {entry["id"] for entry in entries} != archived.keys():
        raise ValueError("Expected four archived fitting frames")
    saved = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if (saved["version"], saved["epochs"], saved["snapshot"]) != (3, 2000, SNAPSHOT_SHA256):
        raise ValueError("Expected the archived 2,000-epoch integer-coordinate fit")
    axes, materials = saved["coordinate_sizes"], saved["materials"]
    model = NativeReader(len(materials), axes).eval()
    model.load_state_dict(saved["weights"])
    frames = []
    for entry in entries:
        name = entry["id"]
        source = args.root / "frames" / name / "rgb.png"
        logits, xyz_logits, affinity_logits = model(native_rgb(source)[None])
        confidence, ids = (value.numpy() for value in logits[0].softmax(0).max(0))
        xyz = torch.stack([axis.argmax(0) for axis in xyz_logits[0].split(axes)], dim=-1).numpy()
        points = xyz.reshape(-1, 3)
        affinity = affinity_logits[0].numpy()
        groups, choices = source_choices(ids, xyz, affinity, confidence)
        builds = {name: decode_collapsed(points, selected, ids, confidence, materials)
                  for name, selected in choices.items()}
        thresholds = threshold_replays(ids, xyz, affinity, confidence, materials)
        if builds["independent"] != predict(source, args.checkpoint, decoder="independent"):
            raise ValueError(f"Source control differs from the normal RGB-only entry point for {name}")
        if {tuple(block["xyz"]) for block in builds["independent"]["blocks"]} != {
                tuple(block["xyz"]) for block in builds["voxel_pool"]["blocks"]}:
            raise ValueError(f"Voxel pooling must preserve independent coordinate support for {name}")

        # Load the scoring labels only after all RGB-only builds have been frozen.
        _, owners, visible = frame(args.root, entry, "train")
        truth = {tuple(block["xyz_world"]): block["block_id"] for block in visible.values()}
        owner_material = {block["id"]: block["block_id"] for block in visible.values()}
        origin = np.asarray(list(truth)).min(0).tolist()
        known = owner_edges(owners, visible, tuple(saved["size"])).numpy().ravel()
        labeled = choices["independent"] & (known > 0)
        reference_groups = buckets(np.flatnonzero(labeled), known[labeled])
        groups["reference_owner"] = reference_groups
        choices.update(labeled_independent=labeled,
                       reference_owner=modal_groups(reference_groups, points, ids.ravel(), confidence.ravel()))
        for method in ("labeled_independent", "reference_owner"):
            builds[method] = decode_collapsed(points, choices[method], ids, confidence, materials)
        control_sets = placement_sets(builds["independent"], owners, visible, truth, origin)
        arms = {}
        for method, build in builds.items():
            ordinary = score_build(entry, build, owners, visible)
            ordinary["registration"] = list(ordinary["registration"])
            ordinary.pop("id")
            ordinary.pop("family")
            fixed = fixed_score(entry, build, owners, visible, truth, origin)
            fixed.pop("id")
            fixed.pop("family")
            positions = placement_sets(build, owners, visible, truth, origin)
            arms[method] = dict(ordinary=ordinary, training_origin=fixed,
                                versus_independent=changes(control_sets, positions),
                                selected_patches=int(choices[method].sum()),
                                final_blocks=len(build["blocks"]))
            if method in groups:
                arms[method]["grouping"] = grouping_errors(groups[method], known, choices[method], owner_material)
            archive_key = {"independent": "original_independent", "labeled_independent": "labeled_independent",
                           "reference_owner": "joint_plurality_per_owner"}.get(method)
            if archive_key:
                for align, score in (("ordinary", ordinary), ("training_origin", fixed)):
                    if dict(id=name, family=entry["family"], **score) != archived[name][archive_key][align]:
                        raise ValueError(f"Archived {method} {align} control differs on {name}")
        threshold_scores = {}
        for threshold, (logits, group_count, build) in thresholds.items():
            score = fixed_score(entry, build, owners, visible, truth, origin)
            score.pop("id")
            score.pop("family")
            threshold_scores[threshold] = dict(training_origin=score, groups=group_count,
                                               edges=edge_errors(ids, logits, known, owner_material))
        frames.append(dict(**entry, rgb_sha256=digest(source), arms=arms,
                           affinity_edges=edge_errors(ids, affinity, known, owner_material),
                           affinity_threshold_replay=threshold_scores))
        parts = [f"{method} {arms[method]['training_origin']['own_id']} own+ID" for method in POLICIES]
        print(f"{name}: {'; '.join(parts)}", flush=True)
    return dict(scope="Four original fitting frames in two families. Frozen weights, CPU inference.",
                policies=POLICIES, hashes=hashes, evaluator_sha256=digest(Path(__file__)),
                torch_version=torch.__version__, cpu_threads=torch.get_num_threads(),
                reducer="Group by arm, select exact XYZ and ID plurality, tie by highest supporting patch "
                        "confidence then row-major order; final coordinate collision uses unchanged confidence rule.",
                verification="Independent entry point, archived independent/labeled/reference-owner scores in both "
                             "registrations, and exact voxel coordinate support verified on every image.",
                scoring="Same one-translation ordinary scoring and one fixed training-origin translation. "
                        "Paired preservation counts use only the training origin.",
                arms=rollup(frames), families={family: rollup([row for row in frames if row["family"] == family])
                                              for family in sorted({row["family"] for row in frames})},
                affinity_edges=sum_counters([row["affinity_edges"] for row in frames]), frames=frames,
                affinity_threshold_replay={threshold: dict(
                    training_origin=summarize([row["affinity_threshold_replay"][threshold]["training_origin"]
                                               for row in frames]),
                    groups=sum(row["affinity_threshold_replay"][threshold]["groups"] for row in frames),
                    edges=sum_counters([row["affinity_threshold_replay"][threshold]["edges"] for row in frames]),
                ) for threshold in AFFINITY_THRESHOLDS},
                elapsed_seconds=perf_counter() - start)


def self_test():
    ids = np.array([[1, 1, 1, 2, 2]])
    xyz = np.array([[[0, 0, 0], [0, 0, 0], [0, 0, 0], [0, 0, 0], [1, 0, 0]]])
    confidence = np.array([[.5, .6, .7, .99, .95]])
    affinity = np.ones((2, *ids.shape))
    groups, choices = source_choices(ids, xyz, affinity, confidence)
    assert len(groups["affinity"]) == 1 and len(groups["local_anchor"]) == 2
    assert np.flatnonzero(choices["voxel_pool"]).tolist() == [2, 4]
    assert np.flatnonzero(choices["local_anchor_abstain"]).tolist() == [2]
    stats = grouping_errors(groups["affinity"], np.array([1, 1, 1, 2, 3]), choices["affinity"],
                            {1: "stone", 2: "stone", 3: "dirt"})
    assert stats["same_material_false_merges"] == 1 and stats["minority_known_patches"] == 2
    ids = np.ones((3, 3), dtype=int)
    xyz = np.zeros((3, 3, 3), dtype=int)
    xyz[1, 1, 0] = 1
    assert len(local_anchor_groups(ids, xyz)) == 1
    xyz[:, 2, 0] = 2
    ids[[0, 2], 1] = 0
    assert len(local_anchor_groups(ids, xyz)) == 3  # Equal neighboring cores must not absorb the center.


def main():
    if sys.argv[1:] == ["--self-test"]:
        self_test()
        print("Modal control, local anchor absorption/tie, abstention and merge audit passed")
        return
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "checkpoint", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--snapshot", type=Path, default=Path("datasets/pilot-01/tiny-train.json"))
    parser.add_argument("--archive", type=Path, default=Path("experiments/camera-texture-ruler/owner-aggregation.json"))
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Use a fresh source-grouping receipt path")
    result = run(args)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
