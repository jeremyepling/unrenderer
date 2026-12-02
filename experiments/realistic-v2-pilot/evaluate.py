"""Compare the archived product RGB reader and V2 readers on the same visible-block labels."""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
from time import perf_counter

import numpy as np
import torch

from evaluation.score import score as legacy_score
from evaluation.training_report import panel, summarize, trace
from training.dataset import digest, frame
from unrenderer.native import NativeReader, native_rgb
from unrenderer.predict import predict as legacy_predict


TIERS = {0: "Full-cube construction", 1: "Structural detail", 2: "Decorative detail"}
SHAPES = ("full cubes", "slabs", "stairs", "doors and trapdoors", "fences and gates",
          "panes and thin blocks", "other partial shapes", "unresolved")
SHAPE_KINDS = {"full_cube": SHAPES[0], "slab": SHAPES[1], "stairs": SHAPES[2],
               "door": SHAPES[3], "trapdoor": SHAPES[3], "fence": SHAPES[4],
               "fence_gate": SHAPES[4], "lightning_rod": SHAPES[5], "wall": SHAPES[6]}
# These generic V2 labels were checked against their frozen Java 26.3 native models.
SHAPE_ASSETS_SHA256 = "4508d006323f24fa02876310c192d739af56516eb259000ac50f0909a68c9a2d"
AUDITED_FULL_MODELS = {"glass", "chiseled_bookshelf", "flowering_azalea_leaves"}
AUDITED_PARTIAL_MODELS = {
    "allium", "anvil", "azalea", "azure_bluet", "cornflower", "dandelion", "enchanting_table",
    "lantern", "lectern", "pink_tulip", "poppy", "potted_azalea_bush", "potted_azure_bluet",
    "potted_bamboo", "potted_brown_mushroom", "potted_cherry_sapling", "potted_dandelion",
    "potted_dead_bush", "potted_fern", "potted_mangrove_propagule", "potted_poppy", "short_grass", "vine",
}
ARMS = ("V1 product RGB reader", "V2 native-detail reader, epoch 10")
ARM_DIRS = ("v1-product-rgb", "v2-native-epoch-10")
BASELINE_SHA256 = "be56fc5b7698c44c0f3e5329cb382dc513f45aa1ae8be92c106bfdb1a9709810"
HISTORICAL_CONTEXT = {
    "V1 product RGB reader": dict(visible=10087, frames=36, correct=3154, correct_id=548,
                                  own_id=40, extras=16465,
                                  report="https://github.com/jeremyepling/unrenderer/blob/9309a7c/experiments/product-camera-texture/README.md"),
    "V1 camera, adjacency, pattern/color and additional photographed faces": dict(
        visible=10087, frames=36, correct=5847, correct_id=2876, own_id=800, extras=12464,
        report="https://github.com/jeremyepling/unrenderer/blob/b5fd9f1/experiments/product-pattern-and-openings/README.md"),
}
PAIR_KEYS = ("placement", "position_and_id", "photographed_position_and_id")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


class CachedReader:
    """Run the checkpoint using only an RGB path."""

    def __init__(self, checkpoint, device):
        self.device = device
        saved = torch.load(checkpoint, weights_only=True, map_location="cpu")
        self.version = saved["version"]
        self.size = saved["size"]
        self.materials = saved["materials"]
        self.epoch = saved["epochs"]
        self.seed = saved["seed"]
        self.shuffle_seed = saved.get("shuffle_seed")
        self.snapshot = saved["snapshot"]
        if self.version != 2:
            raise ValueError(f"Unsupported checkpoint format {self.version}")
        self.model = NativeReader(len(self.materials))
        self.model.load_state_dict(saved["weights"])
        self.model.to(device).eval()

    @torch.inference_mode()
    def predict(self, image):
        rgb = native_rgb(image)
        if (rgb.shape[-1], rgb.shape[-2]) != tuple(4*n for n in self.size):
            raise ValueError("Native pilot checkpoint requires its original image dimensions")
        logits, xyz = self.model(rgb[None].to(self.device))[:2]
        confidence, ids = logits[0].softmax(0).max(0)
        points = xyz[0].round().int().permute(1, 2, 0).cpu().tolist()
        foreground = (ids > 0).nonzero().cpu().tolist()
        materials = ids.cpu().tolist()
        scores = confidence.cpu().tolist()
        builds = {}
        for y, x in foreground:
            point = tuple(points[y][x])
            score = scores[y][x]
            if point not in builds or score > builds[point]["material_score"]:
                builds[point] = dict(xyz=point, block_id=self.materials[materials[y][x]-1],
                                     evidence_xy=[x, y], material_score=score)
        return dict(version=1, evidence_size=self.size, blocks=list(builds.values()))


def registration(predicted, truth):
    """Exact coordinate overlap with the original lexicographic tie rule."""
    if not predicted or not truth:
        return (0, 0, 0)
    p = np.asarray(list(predicted), dtype=np.int64)
    t = np.asarray(list(truth), dtype=np.int64)
    lower = t.min(axis=0) - p.max(axis=0)
    upper = t.max(axis=0) - p.min(axis=0)
    ranges = [int(v) + 1 for v in upper - lower]
    yz = ranges[1] * ranges[2]
    volume = ranges[0] * yz
    if volume > np.iinfo(np.int64).max:
        raise ValueError("Coordinate span exceeds exact registration index range")
    basis = np.array((yz, ranges[2], 1), dtype=np.int64)
    # Normalize both arrays before packing so absolute world coordinates do not affect codes.
    true_codes = (t - t.min(axis=0)) @ basis
    predicted_codes = (p.max(axis=0) - p) @ basis
    dense = np.zeros(volume, dtype=np.int64) if volume <= 2_000_000 else None
    sparse = Counter()
    count = max(1, 1_000_000 // len(t))
    for start in range(0, len(p), count):
        codes = (predicted_codes[start:start+count, None] + true_codes).ravel()
        if dense is not None:
            dense += np.bincount(codes, minlength=volume)
        else:
            keys, counts = np.unique(codes, return_counts=True)
            sparse.update(dict(zip(keys.tolist(), counts.tolist(), strict=True)))
    winner = int(dense.argmax()) if dense is not None else min(sparse, key=lambda k: (-sparse[k], k))
    x, rest = divmod(winner, yz)
    y, z = divmod(rest, ranges[2])
    return tuple(int(base) + offset for base, offset in zip(lower, (x, y, z), strict=True))


def reference_shape(block):
    kind = block.get("geometry_kind")
    material = block["block_id"].split(":")[-1]
    if kind == "full_cube" or material.endswith("_slab") and "type=double" in block.get("state", ""):
        return SHAPES[0]
    if material == "iron_bars" or material == "glass_pane" or material.endswith("_glass_pane"):
        return SHAPES[5]
    if kind == "model":
        if material in AUDITED_FULL_MODELS:
            return SHAPES[0]
        if material in AUDITED_PARTIAL_MODELS:
            return SHAPES[6]
    return SHAPE_KINDS.get(kind, SHAPES[-1])


def estimated_shape(material, categories):
    # The fixed decoder emits IDs and has no state readout. A slab ID can be a double slab.
    if material.endswith("_slab"):
        return SHAPES[-1]
    observed = categories.get(material, ())
    return next(iter(observed)) if len(observed) == 1 else SHAPES[-1]


def frame_result(build, owners, visible, vocabulary, categories, shared_vocabulary=()):
    truth = {tuple(block["xyz_world"]): block for block in visible.values()}
    predicted = {tuple(block["xyz"]): block["block_id"] for block in build["blocks"]}
    if len(predicted) != len(build["blocks"]):
        raise ValueError("Duplicate output positions")
    shift = registration(predicted, truth)
    traced = trace(build, owners, visible, shift)
    hits = traced.keys() & truth.keys()
    exact = {p for p in hits if traced[p][1] == truth[p]["block_id"]}
    own = {p for p in hits if traced[p][0]}
    extra = traced.keys() - truth.keys()
    cells = (hits, exact, exact & own)
    shared = {p for p, block in truth.items() if block["block_id"] in shared_vocabulary}
    shapes = defaultdict(Counter)
    for p, block in truth.items():
        counts = shapes[reference_shape(block)]
        counts["visible"] += 1
        counts["correct"] += p in hits
        counts["correct_id"] += p in exact
        counts["own"] += p in own
        counts["own_id"] += p in cells[2]
        counts["missing"] += p not in hits
        counts["out_of_vocabulary"] += block["block_id"] not in vocabulary
    for p in extra:
        shapes[estimated_shape(traced[p][1], categories)]["extras"] += 1
    row = dict(registration=shift, visible=len(truth), output=len(traced),
               correct=len(hits), correct_id=len(exact), own=len(own), own_id=len(cells[2]),
               missing=len(truth)-len(hits), extras=len(extra), empty=not traced,
               out_of_vocabulary=sum(counts["out_of_vocabulary"] for counts in shapes.values()),
               shared_vocabulary=dict(visible=len(shared), correct=len(hits & shared),
                                      correct_id=len(exact & shared), own_id=len(cells[2] & shared)),
               shapes=shapes)
    return row, cells, traced


def cohort(root, snapshot, split):
    entries = read(snapshot)["frames"]
    if not entries or len({entry["id"] for entry in entries}) != len(entries):
        raise ValueError("Expected distinct development frame IDs")
    checked = []
    for entry in entries:
        path = root / "frames" / entry["id"] / "frame.json"
        if Path(entry["id"]).name != entry["id"] or entry["id"] in (".", ".."):
            raise ValueError("Invalid development frame ID")
        if digest(path) != entry["frame_sha256"]:
            raise ValueError(f"Changed frame receipt: {entry['id']}")
        record = read(path)
        if (record["split"] != split or record["family"] != entry["family"]
                or record["id"] != entry["id"] or record["tier"] not in TIERS):
            raise ValueError(f"Invalid development split record: {entry['id']}")
        checked.append(dict(entry, tier=record["tier"], scene_id=record["scene_id"],
                            lighting=record["lighting"], angle=record["angle"],
                            rgb_sha256=record["files"]["rgb.png"]))
    return checked


def choose(entries, per_tier):
    selected = []
    for tier in TIERS:
        ranked = sorted((row for row in entries if row["tier"] == tier),
                        key=lambda row: (row["rgb_sha256"], row["id"]))
        families = set()
        for row in ranked:
            if row["family"] not in families:
                selected.append(row)
                families.add(row["family"])
                if len(families) == per_tier:
                    break
        if len(families) != per_tier:
            raise ValueError(f"Too few distinct families in tier {tier}")
    return selected


def catalog(root, entries):
    categories = defaultdict(set)
    for entry in entries:
        labels = root / "frames" / entry["id"] / "labels.json"
        # frame() verifies the same label bytes against the frozen receipt before scoring.
        for block in read(labels)["blocks"]:
            categories[block["block_id"]].add(reference_shape(block))
    return categories


def build_fingerprint(build):
    return hashlib.sha256(json.dumps(build, sort_keys=True).encode()).hexdigest()


def save_build(out, split, arm, frame_id, build):
    path = Path("predictions", split, arm, f"{frame_id}.json")
    destination = out / path
    destination.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(build, sort_keys=True).encode()
    destination.write_bytes(data)
    return dict(build_file=path.as_posix(), build_sha256=hashlib.sha256(data).hexdigest())


def fixed_build_signature(build):
    return {(tuple(block["xyz"]), block["block_id"], tuple(block["evidence_xy"]))
            for block in build["blocks"]}


def verify_reader(checkpoint, reader, root, entry, split, categories, out):
    rgb, owners, visible = frame(root, entry, split)
    private_rgb = out / f"{entry['id']}.png"
    if not private_rgb.exists():
        shutil.copyfile(rgb, private_rgb)
    old = legacy_predict(private_rgb, checkpoint)
    cpu = CachedReader(checkpoint, "cpu").predict(private_rgb)
    if old != cpu:
        raise ValueError("Cached CPU reader differs from production CPU prediction")
    new = reader.predict(private_rgb)
    vocabulary = set(reader.materials)
    for build in (old, new):
        fast, _, _ = frame_result(build, owners, visible, vocabulary, categories)
        legacy = legacy_score(build, visible)
        for key in ("registration", "correct", "missing", "extras", "correct_id"):
            if fast[key] != legacy[key]:
                raise ValueError(f"Registration parity failure: {entry['id']} {key}")
    cpu_blocks, device_blocks = map(fixed_build_signature, (old, new))
    return dict(id=entry["id"], cpu_predictor_exact=True, legacy_registration_exact=True,
                cpu_build_sha256=build_fingerprint(old), device_build_sha256=build_fingerprint(new),
                cpu_only_blocks=len(cpu_blocks - device_blocks), device_only_blocks=len(device_blocks - cpu_blocks))


def paired(baseline, candidate, baseline_extra, candidate_extra, truth):
    gains = dict(zip(PAIR_KEYS, (len(b-a) for a, b in zip(baseline, candidate, strict=True)), strict=True))
    losses = dict(zip(PAIR_KEYS, (len(a-b) for a, b in zip(baseline, candidate, strict=True)), strict=True))
    gains["extras_added"] = len(candidate_extra - baseline_extra)
    losses["extras_removed"] = len(baseline_extra - candidate_extra)
    shapes = defaultdict(Counter)
    for key, a, b in zip(PAIR_KEYS, baseline, candidate, strict=True):
        for sign, changed in (("gained", b-a), ("lost", a-b)):
            for position in changed:
                shapes[reference_shape(truth[position])][f"{key}_{sign}"] += 1
    return dict(gains=gains, losses=losses, shapes=shapes)


def evaluate(root, entries, split, readers, categories, examples, out, intermediates):
    rows = []
    example_ids = {entry["id"] for entry in examples}
    shared_vocabulary = set.intersection(*(vocabulary for _, _, vocabulary in readers))
    for entry in entries:
        rgb, owners, visible = frame(root, entry, split)
        truth = {tuple(block["xyz_world"]): block for block in visible.values()}
        frame_row = dict(entry, arms={}, paired={}, intermediate={})
        comparisons = {}
        extras = {}
        for arm, (label, reader, vocabulary) in zip(ARM_DIRS, readers, strict=True):
            start = perf_counter()
            build = reader.predict(rgb)
            inference_seconds = perf_counter() - start
            result, cells, traced = frame_result(build, owners, visible, vocabulary, categories, shared_vocabulary)
            if entry["id"] in example_ids:
                panel(rgb, owners, visible, traced, out / f"{entry['id']}-{len(comparisons)}.png")
            comparisons[label] = cells
            extras[label] = traced.keys() - truth.keys()
            frame_row["arms"][label] = dict(result, **save_build(out, split, arm, entry["id"], build),
                                           inference_seconds=inference_seconds)
        base, candidate = ARMS
        frame_row["paired"][f"{base} → {candidate}"] = paired(
            comparisons[base], comparisons[candidate], extras[base], extras[candidate], truth)
        for label, reader, vocabulary in intermediates:
            start = perf_counter()
            build = reader.predict(rgb)
            inference_seconds = perf_counter() - start
            result, _, _ = frame_result(build, owners, visible, vocabulary, categories, shared_vocabulary)
            arm = f"v2-native-epoch-{reader.epoch}"
            frame_row["intermediate"][label] = dict(result, **save_build(out, split, arm, entry["id"], build),
                                                   inference_seconds=inference_seconds)
        rows.append(frame_row)
    return rows


def pooled(rows, group="arms"):
    result = {}
    for arm in rows[0][group]:
        by_arm = [row[group][arm] for row in rows]
        shapes = {shape: Counter() for shape in SHAPES}
        shared = Counter()
        for row in by_arm:
            for shape, counts in row["shapes"].items():
                shapes[shape].update(counts)
            shared.update(row["shared_vocabulary"])
        result[arm] = dict(summarize(by_arm), shapes=shapes, shared_vocabulary=shared,
                           **{key: sum(row[key] for row in by_arm)
                              for key in ("visible", "output", "empty", "out_of_vocabulary", "inference_seconds")})
    return result


def pooled_pairs(rows):
    result = {}
    for comparison in rows[0]["paired"]:
        gains, losses = Counter(), Counter()
        shapes = {shape: Counter() for shape in SHAPES}
        for row in rows:
            pair = row["paired"][comparison]
            gains.update(pair["gains"])
            losses.update(pair["losses"])
            for shape, delta in pair["shapes"].items():
                shapes[shape].update(delta)
        result[comparison] = dict(gains=gains, losses=losses, shapes=shapes)
    return result


def reports(rows):
    cohorts = {"All tiers": rows}
    cohorts.update({label: [row for row in rows if row["tier"] == tier] for tier, label in TIERS.items()})
    return {name: dict(frames=len(part), families=len({row["family"] for row in part}),
                       arms=pooled(part), paired=pooled_pairs(part), intermediate=pooled(part, "intermediate"))
            for name, part in cohorts.items()}


def arm_table(arms):
    yield "| Reader | Visible blocks | Output | Correct positions | Photographed positions | Correct ID at position | Photographed owner and ID | Misses | Extras | Position F1 | Position + ID F1 | OOV | Empty frames |"
    yield "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
    for arm, r in arms.items():
        yield (f"| {arm} | {r['visible']} | {r['output']} | {r['correct']} | {r['own']} | {r['correct_id']} | "
               f"{r['own_id']} | {r['missing']} | {r['extras']} | {r['placement_f1']:.2%} | "
               f"{r['typed_f1']:.2%} | {r['out_of_vocabulary']} | {r['empty']} |")


def report_markdown(receipt):
    yield "# Realistic V2 training pilot"
    yield ""
    yield "All held-out comparisons use the same 108 V2 images and their first-hit visible labels. Each output receives the historical coordinate-overlap translation independently. Each checkpoint reads only RGB. V2 readers trained on all three detail tiers together."
    yield ""
    yield "The archived RGB reader is the learned baseline from the old dataset's product camera and texture comparison. It used 1,920 updates across 48 V1 images and an explicitly seeded shuffle. The V2 native-detail fit uses the same architecture and supervised targets, with 2,880 updates across 288 V2 images. The comparison reflects changes in training data, vocabulary, shuffle and update budget."
    yield ""
    yield "This run compares the learned RGB readers and their independent block vote decoder."
    yield ""
    for split in ("validation", "train"):
        title = "Held-out families" if split == "validation" else "Training-image memorization"
        yield f"## {title}"
        yield ""
        if split == "train":
            yield "Six RGB-hash-selected images from distinct training families per tier. The V2 readers saw these images during fitting."
            yield ""
        for cohort_name, data in receipt[split]["summary"].items():
            yield f"### {cohort_name}"
            yield ""
            yield f"{data['frames']} images from {data['families']} families."
            yield ""
            yield from arm_table(data["arms"])
            yield ""
        if split == "train":
            continue
        yield "### IDs in both checkpoint vocabularies"
        yield ""
        yield "This subset counts visible reference blocks whose IDs both readers can emit. It uses the same complete builds and translations as the primary comparison."
        yield ""
        yield "| Tier | Reader | Visible blocks in both vocabularies | Correct positions | Correct ID at position | Photographed owner and ID |"
        yield "|---|---|---:|---:|---:|---:|"
        for cohort_name, data in receipt[split]["summary"].items():
            for arm, row in data["arms"].items():
                counts = row["shared_vocabulary"]
                values = " | ".join(str(counts[key]) for key in ("visible", "correct", "correct_id", "own_id"))
                yield f"| {cohort_name} | {arm} | {values} |"
        yield ""
        if receipt[split]["summary"]["All tiers"]["intermediate"]:
            yield "### Intermediate checkpoints"
            yield ""
            yield "Epoch 1 and 5 are progress checks on the same held-out frames. The epoch 10 comparison was fixed before scoring."
            yield ""
            for cohort_name, data in receipt[split]["summary"].items():
                yield f"#### {cohort_name}"
                yield ""
                yield from arm_table(data["intermediate"])
                yield ""
        for cohort_name, data in receipt[split]["summary"].items():
            yield f"### Placement changes and shapes on {cohort_name.lower()}"
            yield ""
            yield "| Comparison | Positions gained / lost | Correct IDs gained / lost | Photographed exact IDs gained / lost | Extras added / removed |"
            yield "|---|---:|---:|---:|---:|"
            for comparison, pair in data["paired"].items():
                gains, losses = pair["gains"], pair["losses"]
                values = " | ".join(f"{gains[key]} / {losses[key]}" for key in PAIR_KEYS)
                yield f"| {comparison} | {values} | {gains['extras_added']} / {losses['extras_removed']} |"
            yield ""
            yield "| Shape | Reader | Visible blocks | Correct positions | Correct ID at position | Photographed owner and ID | Misses | Extras of predicted shape |"
            yield "|---|---|---:|---:|---:|---:|---:|---:|"
            for shape in SHAPES:
                for arm, row in data["arms"].items():
                    counts = row["shapes"][shape]
                    yield f"| {shape} | {arm} | " + " | ".join(str(counts.get(key, 0)) for key in
                        ("visible", "correct", "correct_id", "own_id", "missing", "extras")) + " |"
            yield ""
    yield "## Historical V1 product results"
    yield ""
    yield "The archived rows use 36 old images and 10,087 visible reference blocks. The hybrid used fixed filtered output counts and the camera build's translation. Treat these as historical context across cohorts and evaluate the matched V2 results above for the effect of the new fit."
    yield ""
    yield "| V1 method | Correct positions | Correct ID at position | Photographed owner and ID | Extras |"
    yield "|---|---:|---:|---:|---:|"
    for method, row in receipt["historical_v1"].items():
        yield f"| [{method}]({row['report']}) | {row['correct']} | {row['correct_id']} | {row['own_id']} | {row['extras']} |"
    yield ""
    yield "The latest face-anchor result measured correctly recovered local face crops. Depth and normals qualified 15 of 60 candidate additions versus 14 of 60 for RGB seams. Its metric covers a different reconstruction stage. [Face crop transfer report](https://github.com/jeremyepling/unrenderer/blob/4497af1/experiments/face-anchor-neighbors/TRANSFER.md)"
    yield ""
    yield "A photographed position requires the winning sample to belong to the registered block. OOV counts visible blocks with IDs absent from the checkpoint vocabulary. The three construction tiers describe scene versions. Shape groups use evaluated native state and geometry. Generic labels use audited Java 26.3 model shapes when available. Extras use a shape only when the observed reference IDs unambiguously support it. The readers predict block IDs. Slab extras and IDs without a supported shape are unresolved."
    yield ""
    verify = [row for proof in receipt["verification"].values() for row in proof]
    quiet = sum(not (row["cpu_only_blocks"] or row["device_only_blocks"]) for row in verify)
    yield (f"On {len(verify)} reader-and-image checks, the cached CPU predictor and exact overlap registration "
           f"reproduced the established CPU path. {quiet} also had identical CPU and {receipt['device'].upper()} "
           "decoded positions, IDs and winning evidence pixels. See the receipt for build hashes and differences.")
    yield ""
    yield "## Fixed examples"
    yield ""
    yield "Two images per tier were selected by RGB SHA-256 before scoring, one image per selected family in each tier."
    yield ""
    for example in receipt["validation"]["examples"]:
        yield f"- {TIERS[example['tier']]} / {example['id']} " + " · ".join(
            f"[{arm}]({example['id']}-{i}.png)" for i, arm in enumerate(ARMS))
    yield ""
    yield "[Per-frame scores, paired changes and reproducibility receipt](scores.json)"


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "train", "validation", "baseline", "native", "out"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--native-intermediate", nargs=2, type=Path, metavar=("EPOCH1", "EPOCH5"))
    return parser.parse_args()


def main():
    args = arguments()
    start = perf_counter()
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable in the selected Python environment")

    train = cohort(args.root, args.train, "train")
    validation = cohort(args.root, args.validation, "validation")
    if len(train) != 288 or len(validation) != 108:
        raise ValueError("Expected the complete 288/108 realistic V2 manifest")
    if {row["family"] for row in train} & {row["family"] for row in validation}:
        raise ValueError("Training and validation families overlap")
    for split, expected in ((train, 96), (validation, 36)):
        if Counter(row["tier"] for row in split) != {tier: expected for tier in TIERS}:
            raise ValueError("Unexpected construction-tier balance")

    args.out.mkdir(parents=True, exist_ok=False)
    train_panel = choose(train, 6)
    examples = choose(validation, 2)
    categories = catalog(args.root, validation + train_panel)
    checkpoints = (args.baseline, args.native)
    readers = []
    intermediates = []
    checkpoint_metadata = {}
    verification = {}
    proof_root = args.out / "standalone-rgb"
    proof_root.mkdir()
    expected_shapes = ((2, 40, [360, 225]), (2, 10, [360, 225]))
    for label, checkpoint, (version, epoch, size) in zip(ARMS, checkpoints, expected_shapes, strict=True):
        reader = CachedReader(checkpoint, args.device)
        if (reader.version, reader.epoch, reader.size, reader.seed) != (version, epoch, size, 17):
            raise ValueError(f"Wrong checkpoint settings for {label}")
        if label != ARMS[0] and reader.snapshot != digest(args.train):
            raise ValueError(f"Wrong training snapshot for {label}")
        if label == ARMS[0] and digest(checkpoint) != BASELINE_SHA256:
            raise ValueError("The archived product RGB checkpoint hash differs")
        checkpoint_metadata[label] = dict(
            file=str(checkpoint.resolve()), sha256=digest(checkpoint), input_size=reader.size,
            architecture_version=reader.version, epoch=reader.epoch, seed=reader.seed,
            shuffle_seed=reader.shuffle_seed,
            optimizer_updates=1920 if label == ARMS[0] else len(train) * reader.epoch,
            training_snapshot_sha256=reader.snapshot, vocabulary=reader.materials)
        readers.append((label, reader, set(reader.materials)))
        verification[label] = [verify_reader(checkpoint, reader, args.root, row, "validation",
                                             categories, proof_root) for row in choose(validation, 1)]

    if args.native_intermediate and not args.verify_only:
        for checkpoint, epoch in zip(args.native_intermediate, (1, 5), strict=True):
            reader = CachedReader(checkpoint, args.device)
            label = f"V2 native-detail reader, epoch {epoch}"
            if (reader.version, reader.epoch, reader.size, reader.seed) != (2, epoch, [360, 225], 17):
                raise ValueError(f"Wrong intermediate checkpoint settings for {label}")
            if reader.snapshot != digest(args.train):
                raise ValueError(f"Wrong training snapshot for {label}")
            checkpoint_metadata[label] = dict(
                file=str(checkpoint.resolve()), sha256=digest(checkpoint), input_size=reader.size,
                architecture_version=reader.version, epoch=reader.epoch, seed=reader.seed,
                shuffle_seed=reader.shuffle_seed,
                optimizer_updates=len(train) * reader.epoch, training_snapshot_sha256=reader.snapshot,
                vocabulary=reader.materials)
            intermediates.append((label, reader, set(reader.materials)))

    receipt = dict(code_commit=subprocess.check_output(
        ["git", "rev-parse", "HEAD"], text=True).strip(), evaluator_sha256=digest(Path(__file__)),
        torch=str(torch.__version__), numpy=np.__version__, device=args.device,
        device_name=torch.cuda.get_device_name() if args.device == "cuda" else None,
        cuda=torch.version.cuda, tf32=False, checkpoints=checkpoint_metadata,
        registration="Maximum exact coordinate overlap, lexicographically smallest translation on ties",
        verification=verification, historical_v1=HISTORICAL_CONTEXT,
        shape_audit=dict(vanilla_client_sha256=SHAPE_ASSETS_SHA256,
                         full_model_ids=sorted(AUDITED_FULL_MODELS),
                         partial_model_ids=sorted(AUDITED_PARTIAL_MODELS)),
        shared_vocabulary=sorted(set.intersection(*(vocabulary for _, _, vocabulary in readers))))
    if args.verify_only:
        (args.out / "verification.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
        return
    for split, entries, snapshot, samples in (("validation", validation, args.validation, examples),
                                               ("train", train_panel, args.train, [])):
        rows = evaluate(args.root, entries, split, readers, categories, samples, args.out,
                        intermediates if split == "validation" else [])
        receipt[split] = dict(snapshot_sha256=digest(snapshot), examples=samples, frames=rows,
                              summary=reports(rows))
        print(f"{split}: scored {len(rows)} images for each of {len(readers)} checkpoints", flush=True)
    receipt["evaluation_wall_seconds"] = perf_counter() - start
    (args.out / "scores.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    (args.out / "README.md").write_text("\n".join(report_markdown(receipt)) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
