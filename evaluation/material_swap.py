"""Replay held-out geometry with material IDs read at its frozen winning patches."""
import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from evaluation.score import score
from evaluation.training_report import summarize, trace
from training.dataset import digest, frame
from unrenderer.native import NativeReader, native_rgb
from unrenderer.predict import predict


GEOMETRIES = ("regression", "relative")
HEADS = (*GEOMETRIES, "classification")
ARCHIVES = ("coordinate-pilot", "relative-pilot")
COMPARISON_COUNTS = (
    "correct_id_gained", "correct_id_lost", "own_id_gained", "own_id_lost",
    "background_top", "background_top_own", "own_with_id_in_vocabulary",
)


def archived_scores(archive, snapshot_sha):
    archived = {}
    hashes = {}
    for name in ARCHIVES:
        path = archive / name / "scores.json"
        receipt = json.loads(path.read_text(encoding="utf-8"))
        if (receipt["snapshot"], receipt["split"], receipt["decoder"]) != (
                snapshot_sha, "validation", "independent"):
            raise ValueError(f"Archived score settings disagree with the fixed replay: {path}")
        hashes[name] = digest(path)
        for checkpoint in receipt["checkpoints"]:
            archived[Path(checkpoint["checkpoint"]).stem] = checkpoint
    if archived.keys() != set(HEADS):
        raise ValueError("Expected archived scores for all three pilot checkpoints")
    return archived, hashes


def load_reader(path, expected_sha):
    if digest(path) != expected_sha:
        raise ValueError(f"Checkpoint differs from archived pilot: {path}")
    saved = torch.load(path, weights_only=True, map_location="cpu")
    if saved["version"] not in (2, 3):
        raise ValueError(f"Expected a native reader checkpoint: {path}")
    model = NativeReader(len(saved["materials"]), saved.get("coordinate_sizes")).eval()
    model.load_state_dict(saved["weights"])
    return model, saved["materials"], tuple(saved["size"])


def typed_matches(materials, points, truth):
    return {point for point, material in zip(points, materials, strict=True)
            if point in truth and material == truth[point]}


def fingerprint(values):
    return sha256(json.dumps(values, separators=(",", ":"), sort_keys=True).encode()).hexdigest()


def measure_frame(entry, geometry, build, heads, materials, owners, visible, archived):
    placement = score(build, visible)
    registration = placement["registration"]
    traced = trace(build, owners, visible, registration)
    points = list(traced)
    own = {point for point, (owned, _) in traced.items() if owned}
    truth = {tuple(block["xyz_world"]): block["block_id"] for block in visible.values()}
    size = tuple(build["evidence_size"])
    sampled = np.asarray(Image.fromarray(owners.astype(np.int32)).resize(
        size, Image.Resampling.NEAREST))
    xs = [block["evidence_xy"][0] for block in build["blocks"]]
    ys = [block["evidence_xy"][1] for block in build["blocks"]]
    base_ids = [material for _, material in traced.values()]
    base_matches = typed_matches(base_ids, points, truth)
    base_score = dict(id=entry["id"], family=entry["family"], **placement,
                      own=len(own), own_id=len(base_matches & own))
    if dict(base_score, registration=list(registration)) != archived:
        raise ValueError(f"Archived score did not replay for {geometry} on {entry['id']}")

    alternatives = {}
    learned_matches = set()

    def record(name, matches, background=(), vocabulary=()):
        own_matches = matches & own
        base_own = base_matches & own
        denom = len(truth) + len(points)
        alternatives[name] = dict(
            **{**base_score, "correct_id": len(matches), "own_id": len(own_matches),
               "position_id_f1": 2 * len(matches) / denom if denom else 1},
            correct_id_gained=len(matches - base_matches),
            correct_id_lost=len(base_matches - matches),
            own_id_gained=len(own_matches - base_own),
            own_id_lost=len(base_own - own_matches),
        )
        if name in HEADS:
            alternatives[name].update(
                background_top=len(background), background_top_own=len(background & own),
                own_with_id_in_vocabulary=sum(truth[point] in vocabulary for point in own),
            )

    for head, logits in heads.items():
        winner_logits = logits[:, ys, xs]
        ids = [materials[head][index] for index in winner_logits[1:].argmax(0).tolist()]
        background = {point for point, top in zip(points, winner_logits.argmax(0).tolist(), strict=True)
                      if top == 0}
        if head == geometry and (ids != base_ids or background):
            raise ValueError(f"Incumbent IDs did not replay for {geometry} on {entry['id']}")
        matches = typed_matches(ids, points, truth)
        record(head, matches, background, set(materials[head]))
        learned_matches.update(matches)

    # Supply the label at the winning patch, including when it photographs a different voxel.
    evidence_ids = [visible[int(face)]["block_id"] if face > 0 else None for face in sampled[ys, xs]]
    record("oracle_photographed_id", typed_matches(evidence_ids, points, truth))
    record("oracle_best_learned_id", learned_matches)
    mask = heads[geometry].argmax(0).numpy() != 0
    frozen = dict(
        id=entry["id"], family=entry["family"], registration=registration,
        foreground_patches=int(mask.sum()), foreground_sha256=sha256(mask.tobytes()).hexdigest(),
        winners=len(points),
        positions_and_winning_patches_sha256=fingerprint(sorted(zip(points, xs, ys, strict=True))),
        baseline_build_sha256=fingerprint(build), archived_score_matched=True,
    )
    return frozen, alternatives


def aggregate(rows):
    return dict(**summarize(rows), **{key: sum(row[key] for row in rows)
                                     for key in COMPARISON_COUNTS if key in rows[0]})


@torch.inference_mode()
def analyze(root, snapshot, checkpoints, archive):
    torch.set_num_threads(1)
    snapshot_sha = digest(snapshot)
    archived, archive_hashes = archived_scores(archive, snapshot_sha)
    entries = json.loads(snapshot.read_text(encoding="utf-8"))["frames"]
    frame_ids = {entry["id"] for entry in entries}
    families = sorted({entry["family"] for entry in entries})
    if len(entries) != 16 or len(frame_ids) != 16 or len(families) != 8:
        raise ValueError("Expected the 16 pilot validation frames from eight families")
    archive_rows = {head: {row["id"]: row for row in archived[head]["frames"]} for head in HEADS}
    if any(rows.keys() != frame_ids for rows in archive_rows.values()):
        raise ValueError("Archived validation frames disagree with the manifest")

    paths = {head: checkpoints / archived[head]["checkpoint"] for head in HEADS}
    readers = {head: load_reader(path, archived[head]["sha256"]) for head, path in paths.items()}
    materials = {head: reader[1] for head, reader in readers.items()}
    if len({tuple(reader[2]) for reader in readers.values()}) != 1:
        raise ValueError("Checkpoint evidence grids differ")
    size = readers[HEADS[0]][2]
    rows = {geometry: defaultdict(list) for geometry in GEOMETRIES}
    frozen_rows = {geometry: [] for geometry in GEOMETRIES}
    for entry in entries:
        rgb_path, owners, visible = frame(root, entry, "validation")
        rgb = native_rgb(rgb_path)
        if (rgb.shape[-1], rgb.shape[-2]) != tuple(4 * n for n in size):
            raise ValueError(f"Checkpoint evidence grid differs from the RGB: {entry['id']}")
        heads = {head: reader[0](rgb[None])[0][0] for head, reader in readers.items()}
        for geometry in GEOMETRIES:
            baseline = predict(rgb_path, paths[geometry], decoder="independent")
            frozen, alternatives = measure_frame(
                entry, geometry, baseline, heads, materials, owners, visible,
                archive_rows[geometry][entry["id"]],
            )
            frozen_rows[geometry].append(frozen)
            for name, row in alternatives.items():
                rows[geometry][name].append(row)

    def report_arm(arm_rows):
        return dict(**aggregate(arm_rows), frames=arm_rows,
                    families={family: aggregate([r for r in arm_rows if r["family"] == family])
                              for family in families})

    swaps = {geometry: dict(frozen_geometry=frozen_rows[geometry],
                            material_arms={name: report_arm(arm_rows)
                                           for name, arm_rows in rows[geometry].items()})
             for geometry in GEOMETRIES}
    sources = (analyze, predict, score, trace, summarize, NativeReader, frame)
    source_hashes = {source.__name__: digest(Path(source.__code__.co_filename))
                     for source in sources if source is not NativeReader}
    source_hashes["NativeReader"] = digest(Path(NativeReader.forward.__code__.co_filename))
    return dict(
        snapshot=snapshot_sha, split="validation", frames=entries, families=families,
        checkpoint_sha256={head: archived[head]["sha256"] for head in HEADS},
        archive_sha256=archive_hashes, code_sha256=source_hashes, torch=str(torch.__version__),
        device="cpu", decoder="independent", evidence_size=size,
        material_rule="Best non-background logit at the frozen winner patch. Background top is counted, and the voxel stays in the build.",
        oracle_photographed_id="Reference ID of the block photographed at that same winner patch. A background patch receives no credit.",
        oracle_best_learned_id="Reference chooser over the three learned IDs at the same winner patch, including the incumbent.",
        geometry=swaps,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "snapshot", "checkpoints", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--archive", type=Path, default=Path("experiments/vote-round"))
    args = parser.parse_args()
    receipt = analyze(args.root, args.snapshot, args.checkpoints, args.archive)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as file:
        json.dump(receipt, file, indent=2)
        file.write("\n")


if __name__ == "__main__":
    main()
