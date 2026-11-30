"""Round-trip reference foreground, XYZ and IDs through the frozen four-image native decoder."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import torch

from evaluation.calibrated_depth_pilot import check_hash, score_build
from evaluation.depth_prior_pilot import fixed_score, report_placement
from evaluation.depth_prior_vote_spread import decode_collapsed
from evaluation.material_swap import fingerprint
from evaluation.position_support import CHECKPOINT_SHA256, SNAPSHOT_SHA256
from evaluation.pretrained_lattice_phase import located_sets, preservation
from training.dataset import digest, frame, targets
from unrenderer.native import NativeReader, native_rgb
from unrenderer.predict import predict


ARCHIVE_SHA256 = "a68f842112b27c35c25860e0f2584162839ea46578166746c0759945cfc3102a"
CONTROL = "frozen_source"
FULL = "full_reference"
FULL_PLUS_FALSE = "full_reference_with_source_false_foreground"
ALIGNMENTS = ("ordinary", "fixed_source_registration", "fixed_training_origin")


def decode(points, ids, confidence, materials):
    return decode_collapsed(points.reshape(-1, 3), (ids > 0).ravel(), ids, confidence, materials)


def input_arms(source_xyz, source_id, target_xyz, target_id):
    source_foreground = source_id > 0
    reference_foreground = target_id > 0
    overlap = source_foreground & reference_foreground
    xyz_swap = np.where(overlap[..., None], target_xyz, source_xyz)
    id_swap = np.where(overlap, target_id, source_id)
    full_xyz = np.where(reference_foreground[..., None], target_xyz, source_xyz)
    return {
        CONTROL: (source_xyz, source_id),
        "reference_xyz_on_source_foreground": (xyz_swap, source_id),
        "reference_id_on_source_foreground": (source_xyz, id_swap),
        "reference_xyz_and_id_on_source_foreground": (xyz_swap, id_swap),
        FULL: (target_xyz, target_id),
        FULL_PLUS_FALSE: (full_xyz, np.where(reference_foreground, target_id, source_id)),
    }


def pairing(rows):
    results = defaultdict(lambda: defaultdict(lambda: defaultdict(Counter)))
    for row in rows:
        for arm, alignments in row["versus_source"].items():
            for alignment, metrics in alignments.items():
                for field, counts in metrics.items():
                    results[arm][alignment][field].update(counts)
    return results


@torch.inference_mode()
def run(args):
    started = perf_counter()
    torch.set_num_threads(1)
    check_hash(args.snapshot, SNAPSHOT_SHA256)
    check_hash(args.checkpoint, CHECKPOINT_SHA256)
    check_hash(args.archive, ARCHIVE_SHA256)
    saved = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if (saved["version"], saved["snapshot"], saved["size"], saved["epochs"]) != (
            2, SNAPSHOT_SHA256, [360, 225], 200):
        raise ValueError("Expected the original 200-epoch native regression control")
    archived = json.loads(args.archive.read_text(encoding="utf-8"))
    checkpoint = next(row for row in archived["checkpoints"] if row["sha256"] == CHECKPOINT_SHA256)
    original_scores = {row["id"]: row for row in checkpoint["frames"]}
    entries = json.loads(args.snapshot.read_text(encoding="utf-8"))["frames"]
    if len(entries) != 4 or original_scores.keys() != {entry["id"] for entry in entries}:
        raise ValueError("Archived decoder scores must cover exactly the frozen four fitting frames")
    materials = saved["materials"]
    vocabulary = {material: index + 1 for index, material in enumerate(materials)}
    model = NativeReader(len(materials)).eval()
    model.load_state_dict(saved["weights"])
    receipts = []
    for entry in entries:
        identifier = entry["id"]
        image = args.root / "frames" / identifier / "rgb.png"
        logits, xyz, _ = model(native_rgb(image)[None])
        confidence, ids = logits[0].softmax(0).max(0)
        confidence, source_id = confidence.numpy(), ids.numpy()
        source_xyz = xyz[0].round().int().permute(1, 2, 0).numpy()
        original = decode(source_xyz, source_id, confidence, materials)
        if original != predict(image, args.checkpoint, decoder="independent"):
            raise ValueError(f"Post-vote replay differs from the production independent decoder: {identifier}")

        # Source inference is final before the first-hit labels enter or modify any vote.
        _, owners, visible = frame(args.root, entry, "train")
        truth = {tuple(block["xyz_world"]): block["block_id"] for block in visible.values()}
        if not set(truth.values()) <= vocabulary.keys():
            raise ValueError(f"A training-truth block ID is outside the frozen vocabulary: {identifier}")
        origin = np.asarray(tuple(truth)).min(0).tolist()
        target_id, target_xyz = targets(owners, visible, tuple(saved["size"]), vocabulary)
        target_xyz = target_xyz.transpose(1, 2, 0).astype(np.int64)
        source_fg, truth_fg = source_id > 0, target_id > 0
        false_fg = source_fg & ~truth_fg
        expected_samples = len(np.unique(target_xyz[truth_fg], axis=0))
        arms = input_arms(source_xyz, source_id, target_xyz, target_id)
        build_outputs = {arm: decode(points, ids, confidence, materials) for arm, (points, ids) in arms.items()}
        if build_outputs[CONTROL] != original:
            raise ValueError("The frozen source vote arm changed its output")

        original_score = score_build(entry, original, owners, visible)
        if dict(original_score, registration=list(original_score["registration"])) != original_scores[identifier]:
            raise ValueError(f"Archived native regression score did not replay: {identifier}")
        alignments = {"fixed_source_registration": original_score["registration"], "fixed_training_origin": origin}
        all_scores, placed, evidence = {}, {}, {}
        for arm, output in build_outputs.items():
            ordinary = original_score if arm == CONTROL else score_build(entry, output, owners, visible)
            scores = dict(ordinary=ordinary)
            for name, shift in alignments.items():
                scores[name] = fixed_score(entry, output, owners, visible, truth, shift)
            all_scores[arm] = scores
            placed[arm] = {name: located_sets(output, owners, visible, truth, row["registration"])
                           for name, row in scores.items()}
            input_mask = arms[arm][1] > 0
            winners = [tuple(block["evidence_xy"]) for block in output["blocks"]]
            evidence[arm] = dict(active_foreground_patches=int(input_mask.sum()),
                                 active_false_source_patches=int((input_mask & false_fg).sum()),
                                 false_source_winners=sum(bool(false_fg[y, x]) for x, y in winners),
                                 decoded_build_sha256=fingerprint(output))
        positive = all_scores[FULL]["fixed_training_origin"]
        if (positive["own_id"] != expected_samples or positive["correct"] != expected_samples
                or positive["extras"] != 0 or len(build_outputs[FULL]["blocks"]) != expected_samples):
            raise ValueError(f"Positive label-to-decoder round trip lost sampled owners: {identifier}")
        receipts.append(dict(
            id=identifier, family=entry["family"], frame_sha256=entry["frame_sha256"], control_matched=True,
            visible_blocks=len(truth), visible_blocks_sampled=expected_samples,
            reference_foreground_patches=int(truth_fg.sum()), source_foreground_patches=int(source_fg.sum()),
            retained_false_source_patches=int(false_fg.sum()), missed_reference_patches=int((truth_fg & ~source_fg).sum()),
            scores=all_scores, evidence=evidence,
            versus_source={arm: {alignment: preservation(placed[CONTROL][alignment], placed[arm][alignment])
                                 for alignment in ALIGNMENTS} for arm in arms if arm != CONTROL},
        ))
        print(f"{identifier}: source replay and complete sampled reference round trip verified", flush=True)
    return dict(
        scope="Four fitting images, original frozen native regression, and reference-assisted decoder controls.",
        substitution="XYZ and ID swaps replace one or both fields only where predicted foreground has a known "
                     "first-hit owner. Full reference installs all sampled true foreground and removes background "
                     "votes. Its separate false-foreground arm preserves original source background-label votes. "
                     "Every arm reuses original per-patch confidence and strict winner and rounding rules.",
        origins="The ordinary score fits one whole-build integer translation per arm. Fixed source scores reuse the "
                "original fitted translation. Fixed training-origin scores use the label target coordinate origin, "
                "the per-axis minimum visible XYZ. Native sampling uses the exact training and scoring nearest raster.",
        checkpoint_sha256=CHECKPOINT_SHA256, snapshot_sha256=SNAPSHOT_SHA256, archive_sha256=ARCHIVE_SHA256,
        evaluator_sha256=digest(Path(__file__)), visible_blocks=sum(row["visible_blocks"] for row in receipts),
        visible_blocks_sampled=sum(row["visible_blocks_sampled"] for row in receipts),
        arms={arm: {alignment: report_placement([row["scores"][arm][alignment] for row in receipts])
                    for alignment in ALIGNMENTS} for arm in receipts[0]["scores"]},
        versus_source=pairing(receipts), frames=receipts, elapsed_seconds=perf_counter() - started,
        device="cpu", torch=str(torch.__version__),
    )


def self_test():
    source_xyz = np.array([[[0, 0, 0], [1, 0, 0], [2, 0, 0], [3, 0, 0]]])
    target_xyz = np.array([[[5, 0, 0], [6, 0, 0], [0, 0, 0], [5, 0, 0]]])
    source_id = np.array([[2, 0, 1, 1]])
    target_id = np.array([[1, 2, 0, 1]])
    arms = input_arms(source_xyz, source_id, target_xyz, target_id)
    np.testing.assert_array_equal(arms["reference_xyz_on_source_foreground"][0][0, :, 0], [5, 1, 2, 5])
    np.testing.assert_array_equal(arms["reference_id_on_source_foreground"][1], [[1, 0, 1, 1]])
    np.testing.assert_array_equal(arms[FULL_PLUS_FALSE][1], [[1, 2, 1, 1]])
    confidence = np.array([[.5, .9, .8, .5]])
    full = decode(*arms[FULL], confidence, ["stone", "bricks"])
    mixed = decode(*arms[FULL_PLUS_FALSE], confidence, ["stone", "bricks"])
    assert len(full["blocks"]) == 2 and len(mixed["blocks"]) == 3
    assert full["blocks"][0]["evidence_xy"] == [0, 0]


def main():
    if sys.argv[1:] == ["--self-test"]:
        self_test()
        print("Synthetic localized swaps, background retention, duplicate XYZ and winner tie passed")
        return
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    for name, path in (("snapshot", "datasets/pilot-01/tiny-train.json"),
                       ("checkpoint", "../native-ownership/runs/native-ownership/reader.pt"),
                       ("archive", "experiments/native-ownership/comparison/scores.json")):
        parser.add_argument("--" + name, type=Path, default=Path(path))
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Use a fresh private round-trip output path")
    result = run(args)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
