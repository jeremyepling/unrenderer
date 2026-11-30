"""Fit a small source proposal verifier on frozen fitting families only."""

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from evaluation.calibrated_depth_pilot import (
    BASELINE_SHA256, CAMERA_SHA256, TRAIN_CACHE_SHA256, check_hash, load_training_cache,
)
from evaluation.calibrated_depth_support import CALIBRATION_SHA256, read_frozen_calibration
from evaluation.camera_relative_pilot import DEVELOPMENT_SHA256, TRAIN_SHA256, cohort, common_checkpoint_settings
from evaluation.depth_offset_headroom import translation
from evaluation.depth_prior_pilot import SECONDARY_CACHE_SHA256, secondary_receipts
from evaluation.pretrained_normal_audit import NORMAL_SHA256
from evaluation.pretrained_plane_continuity import receipt
from evaluation.pretrained_plane_smoothing import primary_inputs, secondary_inputs
from evaluation.pretrained_pose_depth_ablation import POSE_RECEIPT_SHA256
from evaluation.secondary_depth_check import SECONDARY_SHA256
from evaluation.specialist_candidate_audit import (
    AFFINE, ARMS, CAMERA, NATIVE, NORMALS, photographed_samples, source_proposals, write_json,
)
from training.dataset import digest, frame
from unrenderer.camera_relative import load_reader, patch_rays
from unrenderer.native import NativeReader


TRAIN_NORMAL_RECEIPT = "e8155b3ca7aebdbaba818341b6070498b7084c223a65172d50e780878bfbeda5"
FEATURES = ("class_confidence", "class_margin", "independent_family_fraction", "log_distinct_voxel_patches",
            "touching_patch_matches", "touching_flat_matches", "touching_cut_matches")
INDEPENDENT_FAMILIES = (1, 2, 4)
CV_FOLDS = 4
MARGINS = (.0, .002, .005, .01, .02, .05, .1, None)
L2 = .02
REPLACEMENT_FRACTION = .10


class NativeEvidence:
    def __init__(self, model):
        self.model = model
        self.confidence = self.margin = None

    def __call__(self, rgb):
        result = self.model(rgb)
        probabilities = result[0][0].softmax(0).topk(2, dim=0).values.numpy()
        self.confidence, self.margin = probabilities[0], probabilities[0] - probabilities[1]
        return result


@dataclass
class Bank:
    points: np.ndarray
    cells: np.ndarray
    patches: np.ndarray
    classes: np.ndarray
    features: np.ndarray
    patch_support: np.ndarray
    donor: np.ndarray


@dataclass
class GradedFrame:
    entry: dict
    bank: Bank
    donor_build: dict
    shift: list
    truth: dict
    patch_owners: np.ndarray
    owners: list
    own_labels: np.ndarray
    weights: np.ndarray


def independent_family(arm):
    if arm == NATIVE:
        return 1
    return 2 if arm in (CAMERA, NORMALS) else 4


def patch_neighbors(keys, candidate_cells, patches, n_patches, native_shape, normals, raw_depth):
    height, width = native_shape
    y, x = np.divmod(patches, width)
    flat_normals = normals.reshape(-1, 3)
    norm = np.linalg.norm(flat_normals, axis=-1)
    unit = flat_normals / np.maximum(norm[:, None], 1e-8)
    inv_depth = raw_depth.ravel()
    depth_scale = max(float(np.subtract(*np.quantile(inv_depth, [.75, .25]))), 1e-6)
    local = np.zeros((len(keys), 3), dtype=np.float32)
    for dy, dx in ((0, -1), (0, 1), (-1, 0), (1, 0)):
        row, col = y + dy, x + dx
        in_image = (row >= 0) & (row < height) & (col >= 0) & (col < width)
        neighbor = np.clip(row * width + col, 0, n_patches - 1)
        adjacent_keys = candidate_cells * n_patches + neighbor
        found = np.searchsorted(keys, adjacent_keys)
        same_candidate = in_image & (keys[np.minimum(found, len(keys) - 1)] == adjacent_keys)
        alignment = (unit[patches] * unit[neighbor]).sum(-1)
        gap = np.abs(inv_depth[neighbor] - inv_depth[patches]) / depth_scale
        known = (norm[patches] > 1e-8) & (norm[neighbor] > 1e-8)
        flat = known & (alignment >= .9659) & (gap <= .03)
        cut = (known & (alignment < .8192)) | (gap >= .10)
        local[:, 0] += same_candidate
        local[:, 1] += same_candidate & flat
        local[:, 2] += same_candidate & cut
    return local / 4


def proposal_bank(arms, ranks, origins, native, normal, depth):
    shape = ranks.shape[:2]
    n_patches = int(np.prod(shape))
    cell_blocks = [proposal.points[proposal.valid] - origins[arm] for arm, proposal in arms.items()]
    candidates = np.concatenate(cell_blocks).astype(np.int64, copy=False)
    origins_min = candidates.min(axis=0)
    extents = candidates.max(axis=0) - origins_min + 1
    strides = np.array((extents[1] * extents[2], extents[2], 1))
    if int(np.prod(extents)) * n_patches >= np.iinfo(np.int64).max:
        raise ValueError("Source voxel and patch index do not fit the candidate key")
    codes = (candidates - origins_min) @ strides
    raw_patches = np.concatenate([np.flatnonzero(proposal.valid) for proposal in arms.values()])
    families = np.concatenate([np.full(len(points), independent_family(arm), dtype=np.uint8)
                               for arm, points in zip(arms, cell_blocks, strict=True)])
    keys, inverse = np.unique(codes * n_patches + raw_patches, return_inverse=True)
    cell_codes, patches = np.divmod(keys, n_patches)
    encoded_points, cells = np.unique(cell_codes, return_inverse=True)
    points = np.column_stack(np.unravel_index(encoded_points, tuple(extents))) + origins_min
    family_bits = np.zeros(len(keys), dtype=np.uint8)
    np.bitwise_or.at(family_bits, inverse, families)
    family_count = sum((family_bits & bit) > 0 for bit in INDEPENDENT_FAMILIES)
    support = np.bincount(cells)
    adjacent = patch_neighbors(keys, cell_codes, patches, n_patches, shape, normal, depth)
    features = np.column_stack((native.confidence.ravel()[patches], native.margin.ravel()[patches], family_count / 3,
                                np.log1p(support[cells]), adjacent)).astype(np.float32)
    classes = ranks[..., 0].ravel()[patches]

    base_blocks = arms[AFFINE].build["blocks"]
    base_points = np.asarray([block["xyz"] for block in base_blocks])
    base_xy = np.asarray([block["evidence_xy"] for block in base_blocks])
    donor_keys = ((base_points - origins_min) @ strides) * n_patches + base_xy @ np.array([1, shape[1]])
    donor = np.searchsorted(keys, donor_keys)
    if not np.array_equal(keys[donor], donor_keys):
        raise ValueError("Affine donor winners are missing from the candidate bank")
    return Bank(points, cells, patches, classes, features, support, donor)


def label_candidates(entry, bank, ref_owners, visible, donor_build):
    blocks, owner_map, _ = photographed_samples(ref_owners, visible)
    coordinates = np.asarray([block["xyz_world"] for block in blocks])
    truth = {tuple(block["xyz_world"]): block["block_id"] for block in blocks}
    shift = translation(donor_build, truth)
    source_owner = owner_map[bank.patches]
    known = source_owner >= 0
    label = known & (bank.points[bank.cells] + shift == coordinates[np.maximum(source_owner, 0)]).all(-1)
    # One owner gets one frame-equivalent weight, split across its candidate options. Background
    # is capped at the mean weight of 1 in 5 photographed owners in that frame.
    groups = source_owner + 1
    counts = np.bincount(groups, minlength=len(blocks) + 1)
    weights = 1 / counts[groups]
    weights[~known] *= .2 * np.count_nonzero(counts[1:])
    return GradedFrame(entry, bank, donor_build, shift, truth, owner_map, blocks,
                       label, weights.astype(np.float32))


def sigmoid(values):
    return 1 / (1 + np.exp(-np.clip(values, -35, 35)))


def fit(frames):
    x = np.concatenate([row.bank.features for row in frames])
    y = np.concatenate([row.own_labels for row in frames]).astype(np.float32)
    weights = np.concatenate([row.weights for row in frames])
    weights /= weights.sum()
    mean = weights @ x
    center = x - mean
    std = np.maximum(np.sqrt(weights @ (center * center)), 1e-4)
    design = np.column_stack((np.ones(len(x), dtype=np.float32), center / std))
    penalize = np.diag([0, *([L2] * len(FEATURES))]).astype(np.float32)
    coefficients = np.zeros(design.shape[1], dtype=np.float32)
    weighted_positive = float(weights @ y)
    if not (0 < weighted_positive < 1):
        raise ValueError("Fitting bank needs positive and negative owner proposals")
    coefficients[0] = np.log(weighted_positive / (1 - weighted_positive))
    for _ in range(10):
        estimate = sigmoid(design @ coefficients)
        error = design.T @ (weights * (estimate - y)) + penalize @ coefficients
        hessian = design.T @ ((weights * estimate * (1 - estimate))[:, None] * design) + penalize
        step = np.linalg.solve(hessian, error)
        coefficients -= step
        if np.linalg.norm(step) < 1e-6:
            break
    return dict(mean=mean.tolist(), standard_deviation=std.tolist(), intercept=float(coefficients[0]),
                coefficients=coefficients[1:].tolist(), weighted_positive_fraction=weighted_positive,
                examples=len(x), positive=int(y.sum()))


def model_scores(state, bank):
    design = (bank.features - state["mean"]) / state["standard_deviation"]
    return sigmoid(state["intercept"] + design @ state["coefficients"])


def rule_scores(bank):
    confidence, _, families, support, nearby, _, _ = bank.features.T
    return confidence * families * support * (1 + nearby)


def best_by_cell(bank, scores):
    order = np.lexsort((bank.patches, -scores, bank.cells))
    starts = np.r_[True, np.diff(bank.cells[order]) != 0]
    best = order[starts]
    if not np.array_equal(bank.cells[best], np.arange(len(bank.points))):
        raise ValueError("Candidate list grouped incorrectly")
    return best


def choose(bank, scores, best, margin):
    donor = bank.donor
    if margin is None:
        return donor, donor
    alternatives = best[bank.cells[donor]]
    fixed = np.where(scores[alternatives] - scores[donor] > margin, alternatives, donor)

    available = (bank.patch_support >= 2) & ~np.isin(np.arange(len(best)), bank.cells[fixed])
    entering = best[available]
    count = min(len(entering), int(REPLACEMENT_FRACTION * len(fixed)))
    if count == 0:
        return fixed, fixed
    entering = entering[np.lexsort((entering, -scores[entering]))[:count]]
    slots = np.lexsort((bank.cells[fixed], scores[fixed]))[:count]
    accept = scores[entering] - scores[fixed[slots]] > margin
    swapped = fixed.copy()
    swapped[slots[accept]] = entering[accept]
    if len(np.unique(bank.cells[swapped])) != len(donor):
        raise ValueError("Candidate replacements changed output count")
    return fixed, swapped


def build_from_bank(row, chosen, materials):
    bank = row.bank
    width = row.donor_build["evidence_size"][0]
    blocks = []
    for candidate in chosen:
        y, x = divmod(int(bank.patches[candidate]), width)
        blocks.append(dict(xyz=tuple(map(int, bank.points[bank.cells[candidate]])),
                           block_id=materials[bank.classes[candidate] - 1], evidence_xy=[x, y]))
    return dict(version=1, evidence_size=row.donor_build["evidence_size"], blocks=blocks)


def score_choices(row, chosen, materials, ordinary=False, before=None):
    build = build_from_bank(row, chosen, materials)
    shift = translation(build, row.truth) if ordinary else row.shift
    matches = set()
    typed = set()
    own = set()
    own_id = set()
    for candidate, block in zip(chosen, build["blocks"], strict=True):
        point = tuple(a + b for a, b in zip(block["xyz"], shift, strict=True))
        if point not in row.truth:
            continue
        matches.add(point)
        material_correct = row.truth[point] == block["block_id"]
        if material_correct:
            typed.add(point)
        owner_index = row.patch_owners[row.bank.patches[candidate]]
        if owner_index < 0 or tuple(row.owners[owner_index]["xyz_world"]) != point:
            continue
        own.add(point)
        if material_correct:
            own_id.add(point)

    chosen_points = {tuple(map(int, row.bank.points[row.bank.cells[i]])) for i in chosen}
    donor_points = {tuple(map(int, row.bank.points[row.bank.cells[i]])) for i in row.bank.donor}
    sets = dict(correct=matches, correct_id=typed, own=own, own_id=own_id)
    result = dict(registration=shift, **{key: len(points) for key, points in sets.items()},
                  extras=len(chosen) - len(matches), missing=len(row.truth) - len(matches),
                  new_relative_voxels=len(chosen_points - donor_points),
                  changed_evidence_or_voxel=int((chosen != row.bank.donor).sum()))
    if before is not None:
        changes = {key: dict(gained=len(points - before[key]), lost=len(before[key] - points))
                   for key, points in sets.items()}
        result["changes"] = changes
    return result, sets


def totals(frames):
    rows = list(frames)
    total = Counter()
    for row in rows:
        total.update({key: value for key, value in row.items() if isinstance(value, (int, float))})
    denominator = total["correct"] * 2 + total["extras"] + total["missing"]
    return dict(**total, position_f1=2 * total["correct"] / denominator,
                position_id_f1=2 * total["correct_id"] / denominator,
                changes={metric: {field: sum(row.get("changes", {}).get(metric, {}).get(field, 0) for row in rows)
                                  for field in ("gained", "lost")} for metric in ("correct", "correct_id", "own", "own_id")})


def training_cv(fitting, materials):
    families = sorted({row.entry["family"] for row in fitting})
    reports = []
    metrics = {margin: defaultdict(list) for margin in MARGINS}
    donor_rows = []
    for i in range(CV_FOLDS):
        held_families = set(families[i::CV_FOLDS])
        learned = fit([row for row in fitting if row.entry["family"] not in held_families])
        for row in fitting:
            if row.entry["family"] not in held_families:
                continue
            donor, before = score_choices(row, row.bank.donor, materials)
            donor_rows.append(donor)
            scores = model_scores(learned, row.bank)
            best = best_by_cell(row.bank, scores)
            for margin in MARGINS:
                fixed, swap = choose(row.bank, scores, best, margin)
                metrics[margin]["fixed_footprint"].append(score_choices(row, fixed, materials, before=before)[0])
                metrics[margin]["equal_count_swap"].append(score_choices(row, swap, materials, before=before)[0])
        reports.append(dict(fold=i, held_out_families=sorted(held_families), fit=learned))
        print(f"Training-family CV completed fold {i + 1}/{CV_FOLDS}", flush=True)
    if len(donor_rows) != len(fitting):
        raise ValueError("Training margin CV did not score all fitting captures exactly once")
    baseline = totals(donor_rows)
    choices = [dict(margin=margin, **{name: totals(rows) for name, rows in cells.items()})
               for margin, cells in metrics.items()]
    acceptable = [c for c in choices if c["equal_count_swap"]["extras"] <= baseline["extras"]
                  and c["fixed_footprint"]["own_id"] >= baseline["own_id"]
                  and c["equal_count_swap"]["own_id"] >= baseline["own_id"]]
    selected = max(acceptable, key=lambda cell: (cell["equal_count_swap"]["own_id"],
                   cell["fixed_footprint"]["own_id"], cell["equal_count_swap"]["own"],
                   cell["margin"] if cell["margin"] is not None else float("inf")))
    return dict(affine=baseline, candidates=choices, folds=reports, selected_margin=selected["margin"])


def compare(row, learned, margin, materials):
    source_rule = rule_scores(row.bank)
    source_model = model_scores(learned, row.bank)
    rule_fixed, rule_swap = choose(row.bank, source_rule, best_by_cell(row.bank, source_rule), 0.)
    fit_fixed, fit_swap = choose(row.bank, source_model, best_by_cell(row.bank, source_model), margin)
    arms = dict(rule_fixed_footprint=rule_fixed, rule_equal_count_swap=rule_swap,
                verifier_fixed_footprint=fit_fixed, verifier_equal_count_swap=fit_swap)
    modes = {}
    for mode in ("common_affine", "ordinary"):
        ordinary = mode == "ordinary"
        baseline, before = score_choices(row, row.bank.donor, materials, ordinary)
        modes[mode] = dict(affine=baseline, **{name: score_choices(row, options, materials, ordinary, before)[0]
                                             for name, options in arms.items()})
        for name in ("rule_fixed_footprint", "verifier_fixed_footprint"):
            result = modes[mode][name]
            if any(result[key] != baseline[key] for key in ("registration", "extras", "missing", "correct")):
                raise ValueError("Fixed footprint unexpectedly changed geometry scoring")
    return dict(**row.entry, offered_pairs=len(row.bank.cells), **modes)


def verify_cached_source(audit, name, metadata, arms, ranks):
    path = audit / "candidates" / f"{name}.npz"
    check_hash(path, metadata["candidate_artifact_sha256"])
    with np.load(path, allow_pickle=False) as arrays:
        if not np.array_equal(arrays["material_top3"], ranks):
            raise ValueError(f"Frozen material bank changed on {name}")
        for method in ARMS:
            if (not np.array_equal(arms[method].points, arrays[f"{method}_xyz"])
                    or not np.array_equal(arms[method].valid, arrays[f"{method}_eligible"])):
                raise ValueError(f"Frozen source candidates changed on {name} {method}")


@torch.inference_mode()
def run(args):
    start = perf_counter()
    torch.set_num_threads(1)
    args.train_cache = args.camera_run / "source-depth-train"
    hashes = {role: check_hash(getattr(args, role), expected) for role, expected in (
        ("train", TRAIN_SHA256), ("primary", DEVELOPMENT_SHA256), ("secondary", SECONDARY_SHA256),
        ("pose_receipt", POSE_RECEIPT_SHA256))}
    entries = {role: cohort(getattr(args, role)) for role in ("train", "primary", "secondary")}
    families = {role: {e["family"] for e in manifest} for role, manifest in entries.items()}
    if list(map(len, entries.values())) != [48, 16, 16] or len(set.union(*families.values())) != 40:
        raise ValueError("Run requires 48/16/16 disjoint-family snapshots")
    prior = args.camera_run
    check_hash(prior / "baseline.pt", BASELINE_SHA256)
    check_hash(prior / "camera.pt", CAMERA_SHA256)
    weights = torch.load(prior / "baseline.pt", weights_only=True, map_location="cpu")
    native = NativeReader(len(weights["materials"])).eval()
    native.load_state_dict(weights["weights"])
    capture = NativeEvidence(native)
    camera, saved = load_reader(prior / "camera.pt")
    materials = saved["materials"]
    common_checkpoint_settings(weights, saved, TRAIN_SHA256)
    intrinsic = np.asarray(saved["intrinsic"])
    rays = patch_rays(saved["size"], intrinsic)
    calibration, _, primary_depth = read_frozen_calibration(prior / "calibrated-depth.json")
    train_depth = load_training_cache(args, entries["train"])
    train_normals, train_normal_sha = receipt(args.train_normals, args.train, NORMAL_SHA256)
    if train_normal_sha != TRAIN_NORMAL_RECEIPT:
        raise ValueError("Training normal fields do not match the archived cohort")
    args.out.mkdir(parents=True, exist_ok=False)

    def collect(entry, role, split, read_maps, previous=None):
        name = entry["id"]
        rgb = args.root / "frames" / name / "rgb.png"
        depth, normals, _ = read_maps(entry, rgb)
        arms, ranks, _, origins, _ = source_proposals(rgb, depth, normals, capture, camera, saved, intrinsic, rays,
                                                       calibration)
        if previous is not None:
            verify_cached_source(args.audit, name, previous, arms, ranks)
        bank = proposal_bank(arms, ranks, origins, capture, normals, depth)
        _, owners, visible = frame(args.root, entry, split)
        graded = label_candidates(entry, bank, owners, visible, arms[AFFINE].build)
        if previous and previous["placement"]["common_affine"][AFFINE]["registration"] != graded.shift:
            raise ValueError("Verifier changed frozen affine score-time translation")
        return graded

    def train_maps(entry, rgb):
        return secondary_inputs(args.train_cache, args.train_normals, entry, rgb,
                                train_depth[entry["id"]], train_normals[entry["id"]])

    fitting = []
    for index, entry in enumerate(entries["train"], 1):
        fitting.append(collect(entry, "train", "train", train_maps))
        if index % 8 == 0:
            print(f"Training candidate banks {index}/{len(entries['train'])}", flush=True)
    validation = training_cv(fitting, materials)
    learned = fit(fitting)
    locked = dict(train_snapshot_sha256=TRAIN_SHA256, depth_cache_sha256=TRAIN_CACHE_SHA256,
                  normal_cache_sha256=train_normal_sha, features=FEATURES, ridge_l2=L2,
                  threshold_policy="Maximum common-origin equal-count exact owner+ID among grouped training CV "
                                   "margins at no pooled extras increase and no owner+ID loss in either policy.",
                  model=learned, grouped_cv=validation, device="cpu", torch=str(torch.__version__),
                  elapsed_seconds=perf_counter() - start)
    write_json(args.out / "locked-fit.json", locked)
    del fitting

    # Held-out files are opened only after publishing the local, immutable fit and margin receipt.
    secondary_cache = prior / "source-depth-secondary"
    _, secondary_depth = secondary_receipts(secondary_cache, prior / "secondary-depth.json", entries["secondary"])
    secondary_normals, secondary_normal_sha = receipt(args.secondary_normals, args.secondary, NORMAL_SHA256)
    pose = json.loads(args.pose_receipt.read_text(encoding="utf-8"))["provenance"]
    if secondary_normal_sha != pose["secondary_normal_receipt"]:
        raise ValueError("Secondary normal cache changed")
    prior_audit = json.loads((args.audit / "summary.json").read_text(encoding="utf-8"))

    def primary_maps(entry, rgb):
        name = entry["id"]
        return primary_inputs(prior / "v1-full", entry, rgb, primary_depth[name], pose[name])

    def secondary_maps(entry, rgb):
        name = entry["id"]
        return secondary_inputs(secondary_cache, args.secondary_normals, entry, rgb,
                                secondary_depth[name], secondary_normals[name])

    folds = {}
    for role, split, read_maps in (("primary", "train", primary_maps),
                                   ("secondary", "validation", secondary_maps)):
        archived = {row["id"]: row for row in prior_audit["cohorts"][role]["frames"]}
        outputs = []
        for entry in entries[role]:
            graded = collect(entry, role, split, read_maps, archived[entry["id"]])
            evidence = compare(graded, learned, validation["selected_margin"], materials)
            for mode in ("common_affine", "ordinary"):
                baseline = archived[entry["id"]]["placement"][mode][AFFINE]
                if any(evidence[mode]["affine"][key] != baseline[key] for key in (
                        "correct", "correct_id", "missing", "extras", "own", "own_id", "registration")):
                    raise ValueError("Frozen affine winner metrics did not replay")
            outputs.append(evidence)
        folds[role] = dict(frames=outputs, summary={mode: {arm: totals(row[mode][arm] for row in outputs)
                           for arm in outputs[0][mode]} for mode in ("common_affine", "ordinary")})
        print(f"Scored all {role} frozen frames", flush=True)
    write_json(args.out / "scores.json", dict(
        fit_sha256=digest(args.out / "locked-fit.json"), artifact_sha256=dict(**hashes, baseline=BASELINE_SHA256,
        camera=CAMERA_SHA256, calibration=CALIBRATION_SHA256, secondary_depth_cache=SECONDARY_CACHE_SHA256,
        audit=digest(args.audit / "summary.json"), secondary_normal_cache=secondary_normal_sha),
        code_sha256={op.__name__: digest(Path(op.__code__.co_filename)) for op in (run.__wrapped__, source_proposals,
            translation, frame, primary_inputs, label_candidates)}, numpy=np.__version__, device="cpu",
        scope="Fit learns exact same-owner XYZ rather than material. Inherit the top-1 RGB material of whichever "
              "source patch wins. Frozen RGB checkpoints already used the 48 base fitting images, including "
              "families held out from verifier CV. Both audit comparison folds remain untouched until lock.",
        policies=dict(fixed_footprint="Replace affine evidence only when alternate model score exceeds incumbent by "
                                       "the CV margin; no coordinate changes.",
                      equal_count_swap="At most the top 10 percent of output count may trade a lower-score affine "
                                       "cell for a higher-score observed candidate with two supporting patches. "
                                       "Use the same score margin and keep incumbent when no trade clears it.",
                      control="No fit. Native confidence times independent family fraction, log of distinct voxel "
                              "patches, and one plus exact adjacent-patch agreement. Replace only at positive gain."),
        maximum_voxel_replacement_fraction=REPLACEMENT_FRACTION, elapsed_seconds=perf_counter() - start, folds=folds))


def self_test():
    bank = Bank(points=np.array([[0, 0, 0], [1, 0, 0], [2, 0, 0]]), cells=np.array([0, 0, 1, 2, 2]),
                patches=np.arange(5), classes=np.ones(5, dtype=np.int64), features=np.zeros((5, len(FEATURES))),
                patch_support=np.array([2, 1, 2]), donor=np.array([0, 2]))
    scores = np.array([.2, .8, .5, .9, .6])
    best = best_by_cell(bank, scores)
    fixed, swap = choose(bank, scores, best, 0.)
    assert fixed.tolist() == [1, 2] and np.array_equal(swap, fixed)  # A two-cell donor permits no swaps.
    assert all(np.array_equal(pair, bank.donor) for pair in choose(bank, scores, best, None))
    assert best.tolist() == [1, 2, 3]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true")
    for name in ("root", "camera-run", "train-normals", "secondary-normals", "audit", "out"):
        parser.add_argument(f"--{name}", type=Path)
    for name, default in (("train", "datasets/camera-relative/train.json"),
                          ("primary", "datasets/camera-relative/development.json"),
                          ("secondary", "datasets/camera-relative/secondary.json"),
                          ("pose-receipt", "experiments/pretrained-depth-prior/normal-pose.json")):
        parser.add_argument(f"--{name}", type=Path, default=Path(default))
    args = parser.parse_args()
    if args.self_test:
        self_test()
        print("Stable voxel ranking, fixed coordinates, swap cap and abstention passed")
        return
    if any(getattr(args, name) is None for name in ("root", "camera_run", "train_normals", "secondary_normals", "audit", "out")):
        parser.error("--root, --camera-run, --train-normals, --secondary-normals, --audit and --out are required")
    run(args)


if __name__ == "__main__":
    main()
