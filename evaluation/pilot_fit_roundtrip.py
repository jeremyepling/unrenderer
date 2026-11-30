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
WARMUP_FORWARDS = 2


def decode(points, ids, confidence, materials):
    return decode_collapsed(points.reshape(-1, 3), (ids > 0).ravel(), ids, confidence, materials)


def vote_tensors(outputs):
    logits, xyz, _ = outputs
    confidence, ids = logits[0].softmax(0).max(0)
    return xyz[0].round().int().permute(1, 2, 0), ids, confidence


def cpu_votes(model, rgb):
    start = perf_counter()
    outputs = model(rgb[None])
    forward = perf_counter() - start
    start = perf_counter()
    fields = tuple(value.numpy() for value in vote_tensors(outputs))
    return fields, dict(forward_seconds=forward, votes_seconds=perf_counter() - start)


def cuda_votes(model, rgb):
    started = perf_counter()
    image = rgb[None].to("cuda")
    torch.cuda.synchronize()
    upload = perf_counter() - started
    begin = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start = perf_counter()
    begin.record()
    outputs = model(image)
    end.record()
    end.synchronize()
    forward = perf_counter() - start
    start = perf_counter()
    votes = vote_tensors(outputs)
    torch.cuda.synchronize()
    postprocess = perf_counter() - start
    start = perf_counter()
    fields = tuple(value.cpu().numpy() for value in votes)
    torch.cuda.synchronize()
    return fields, dict(upload_seconds=upload, forward_seconds=forward,
                        forward_event_seconds=begin.elapsed_time(end) / 1_000, votes_seconds=postprocess,
                        download_seconds=perf_counter() - start)


def compare_votes(cpu_fields, cuda_fields, cpu_build, cuda_build):
    coords, ids, confidence = (np.array_equal(old, new) for old, new in zip(cpu_fields, cuda_fields, strict=True))

    def winners(build):
        return {(tuple(block["xyz"]), block["block_id"], tuple(block["evidence_xy"])) for block in build["blocks"]}

    before, after = winners(cpu_build), winners(cuda_build)
    return dict(rounded_xyz_exact=coords, ids_exact=ids, confidence_exact=confidence, winners_exact=before == after,
                build_exact=cpu_build == cuda_build,
                changed_rounded_xyz_patches=int((cpu_fields[0] != cuda_fields[0]).any(-1).sum()),
                changed_id_patches=int((cpu_fields[1] != cuda_fields[1]).sum()),
                changed_confidence_patches=int((cpu_fields[2] != cuda_fields[2]).sum()),
                cpu_winners_absent_on_cuda=len(before - after), cuda_winners_absent_on_cpu=len(after - before))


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
    gpu_model = None
    cuda_setup = dict(requested=args.compare_cuda, device=None, warmups_per_device=0)
    if args.compare_cuda:
        warm = torch.zeros((3, 4 * saved["size"][1], 4 * saved["size"][0]), dtype=torch.float32)
        for _ in range(WARMUP_FORWARDS):
            cpu_votes(model, warm)
        if torch.cuda.is_available():
            torch.backends.cudnn.allow_tf32 = False
            torch.backends.cuda.matmul.allow_tf32 = False
            try:
                gpu_model = NativeReader(len(materials)).eval()
                gpu_model.load_state_dict(saved["weights"])
                gpu_model.to("cuda")
                for _ in range(WARMUP_FORWARDS):
                    cuda_votes(gpu_model, warm)
                cuda_setup.update(device=torch.cuda.get_device_name(), warmups_per_device=WARMUP_FORWARDS)
            except torch.cuda.OutOfMemoryError:
                gpu_model = None
                cuda_setup["fallback_reason"] = "CUDA ran out of memory during warmup"
        else:
            cuda_setup["fallback_reason"] = "CUDA unavailable"
    receipts = []
    for entry in entries:
        identifier = entry["id"]
        image = args.root / "frames" / identifier / "rgb.png"
        rgb = native_rgb(image)
        cpu_fields, cpu_timing = cpu_votes(model, rgb)
        original = decode(*cpu_fields, materials)
        if original != predict(image, args.checkpoint, decoder="independent"):
            raise ValueError(f"Post-vote replay differs from the production independent decoder: {identifier}")
        candidate = None
        cuda_audit = dict(used_for_builds=False, fallback_reason=cuda_setup.get("fallback_reason"))
        if gpu_model is not None:
            try:
                gpu_fields, timing = cuda_votes(gpu_model, rgb)
                candidate = decode(*gpu_fields, materials)
                cuda_audit.update(**compare_votes(cpu_fields, gpu_fields, original, candidate), timing=timing)
            except torch.cuda.OutOfMemoryError:
                cuda_audit["fallback_reason"] = "CUDA ran out of memory during inference"

        # Source inference is final before the first-hit labels enter or modify any vote.
        scoring_started = perf_counter()
        _, owners, visible = frame(args.root, entry, "train")
        truth = {tuple(block["xyz_world"]): block["block_id"] for block in visible.values()}
        if not set(truth.values()) <= vocabulary.keys():
            raise ValueError(f"A training-truth block ID is outside the frozen vocabulary: {identifier}")
        origin = np.asarray(tuple(truth)).min(0).tolist()
        target_id, target_xyz = targets(owners, visible, tuple(saved["size"]), vocabulary)
        target_xyz = target_xyz.transpose(1, 2, 0).astype(np.int64)
        original_score = score_build(entry, original, owners, visible)
        original_archived = original_scores[identifier]
        if dict(original_score, registration=list(original_score["registration"])) != original_archived:
            raise ValueError(f"Archived native regression score did not replay: {identifier}")
        source_fields = cpu_fields
        if candidate is not None:
            gpu_score = score_build(entry, candidate, owners, visible)
            archive_exact = dict(gpu_score, registration=list(gpu_score["registration"])) == original_archived
            exact_fields = all(cuda_audit[key] for key in ("rounded_xyz_exact", "ids_exact", "confidence_exact"))
            use_cuda = exact_fields and cuda_audit["winners_exact"] and cuda_audit["build_exact"] and archive_exact
            cuda_audit.update(archived_ordinary_score_exact=archive_exact, used_for_builds=use_cuda,
                              fallback_reason=None if use_cuda else "CUDA did not exactly replay CPU votes and archive score")
            if use_cuda:
                source_fields = gpu_fields
        source_xyz, source_id, confidence = source_fields
        source_fg, truth_fg = source_id > 0, target_id > 0
        false_fg = source_fg & ~truth_fg
        expected_samples = len(np.unique(target_xyz[truth_fg], axis=0))
        arms = input_arms(source_xyz, source_id, target_xyz, target_id)
        build_outputs = {arm: decode(points, ids, confidence, materials) for arm, (points, ids) in arms.items()}
        if build_outputs[CONTROL] != original:
            raise ValueError("The frozen source vote arm changed its output")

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
            scores=all_scores, evidence=evidence, cpu_timing=cpu_timing, cuda=cuda_audit,
            score_and_reference_seconds=perf_counter() - scoring_started,
            versus_source={arm: {alignment: preservation(placed[CONTROL][alignment], placed[arm][alignment])
                                 for alignment in ALIGNMENTS} for arm in arms if arm != CONTROL},
        ))
        print(f"{identifier}: source replay and complete sampled reference round trip verified", flush=True)
    timed = [row for row in receipts if "timing" in row["cuda"]]
    timing_summary = None
    if timed:
        cpu = sum(row["cpu_timing"]["forward_seconds"] for row in timed)
        cuda = {key: sum(row["cuda"]["timing"][key] for row in timed) for key in timed[0]["cuda"]["timing"]}
        timing_summary = dict(frames=len(timed), cpu_forward_seconds=cpu, cuda_seconds=cuda,
                              forward_wall_speedup=cpu / cuda["forward_seconds"],
                              adopted_frames=sum(row["cuda"]["used_for_builds"] for row in timed))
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
        cuda_comparison=dict(**cuda_setup, paired_timing=timing_summary),
        timing_scope="Optional CUDA comparison uses warm synchronized float32 forwards and records host/device "
                     "transfers independently. Source-image read, output decoding and reference scoring are "
                     "outside forward timing. CPU and optional CUDA run side by side; elapsed time includes both.",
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
    fields = (*arms[FULL], confidence)
    assert compare_votes(fields, fields, full, full)["build_exact"]
    difference = compare_votes(fields, (*arms[FULL_PLUS_FALSE], confidence), full, mixed)
    assert difference["changed_id_patches"] == 1 and difference["cuda_winners_absent_on_cpu"] == 1


def main():
    if sys.argv[1:] == ["--self-test"]:
        self_test()
        print("Synthetic localized swaps, background retention, duplicate XYZ and winner tie passed")
        return
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--compare-cuda", action="store_true", help="Compare warm CPU/CUDA time and require exact replay")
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
