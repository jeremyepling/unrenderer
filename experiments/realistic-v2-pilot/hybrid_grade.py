"""Score already decoded V2 hybrid builds and the saved V2 RGB control."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image

from evaluate import (
    ARMS as NATIVE_ARMS, TIERS, arm_table, catalog, choose, cohort, estimated_shape,
    paired, read, reference_shape, registration, reports,
)
from evaluation.training_report import panel, trace
from training.dataset import digest, frame


NATIVE = NATIVE_ARMS[1]
HYBRID = {
    "multiplier-parent": "V1 hybrid multiplier, before filtering",
    "extra-faces": "V1 hybrid, extra faces",
    "extra-faces-gray-guard": "V1 hybrid, extra faces + grayscale guard",
    "same-crop-broad-atlas": "V1 hybrid, same-crop broad atlas",
}
PAIRS = ((NATIVE, HYBRID["extra-faces"]), (HYBRID["extra-faces"], HYBRID["extra-faces-gray-guard"]),
         (HYBRID["extra-faces"], HYBRID["same-crop-broad-atlas"]))
COUNTS = ("visible", "output", "correct", "correct_id", "own", "own_id", "missing", "extras",
          "empty", "out_of_vocabulary")


def verified(path, fingerprint):
    if digest(path) != fingerprint:
        raise ValueError(f"Frozen source build or proof changed: {path}")
    return read(path)


def grade(build, owners, visible, truth, shift, vocabulary, shared_vocab, categories):
    coords = {tuple(block["xyz"]) for block in build["blocks"]}
    if len(coords) != len(build["blocks"]):
        raise ValueError("Duplicate predicted coordinate")
    traced = trace(build, owners, visible, shift)
    matched = traced.keys() & truth.keys()
    typed = {p for p in matched if traced[p][1] == truth[p]["block_id"]}
    photo = {p for p in matched if traced[p][0]}
    photo_typed = typed & photo
    extra = traced.keys() - truth.keys()
    shapes = defaultdict(Counter)
    for position, block in truth.items():
        counts = shapes[reference_shape(block)]
        counts["visible"] += 1
        counts["correct"] += position in matched
        counts["correct_id"] += position in typed
        counts["own"] += position in photo
        counts["own_id"] += position in photo_typed
        counts["missing"] += position not in matched
        counts["out_of_vocabulary"] += block["block_id"] not in vocabulary
    for position in extra:
        shapes[estimated_shape(traced[position][1], categories)]["extras"] += 1
    shared = {position for position, block in truth.items() if block["block_id"] in shared_vocab}
    summary = dict(registration=shift, visible=len(truth), output=len(coords), correct=len(matched),
                   correct_id=len(typed), own=len(photo), own_id=len(photo_typed),
                   missing=len(truth)-len(matched), extras=len(extra), empty=not coords,
                   out_of_vocabulary=sum(counts["out_of_vocabulary"] for counts in shapes.values()),
                   shared_vocabulary=dict(visible=len(shared), correct=len(matched & shared),
                                          correct_id=len(typed & shared), own_id=len(photo_typed & shared)),
                   shapes=shapes)
    return summary, (matched, typed, photo_typed), extra, traced


def count_witnesses(witnesses, builds, owners, visible, truth, shift):
    names = ("extra-faces", "extra-faces-gray-guard", "same-crop-broad-atlas")
    counts = Counter()
    first, second, broad = (builds[name]["blocks"] for name in names)
    size = tuple(builds[names[0]]["evidence_size"])
    grid = np.asarray(Image.fromarray(owners.astype(np.int32)).resize(size, Image.Resampling.NEAREST))
    for before, after, open_choice, witness in zip(first, second, broad, witnesses, strict=True):
        identity = (witness["xyz"], witness["evidence_xy"])
        if any(identity != (row["xyz"], row["evidence_xy"]) for row in (before, after, open_choice)):
            raise ValueError("Material-only comparison changed coordinates or winning evidence")
        source = witness["branch"]
        counts[source] += 1
        counts[f"{source}/guard_changed"] += before["block_id"] != after["block_id"]
        counts[f"{source}/broad_changed"] += before["block_id"] != open_choice["block_id"]
        position = tuple(a+b for a, b in zip(before["xyz"], shift, strict=True))
        if position not in truth:
            continue
        counts[f"{source}/correct"] += 1
        for name, prediction in zip(names, (before, after, open_choice), strict=True):
            counts[f"{source}/{name}/correct_id"] += prediction["block_id"] == truth[position]["block_id"]
        x, y = witness["evidence_xy"]
        original = visible.get(int(grid[y, x]))
        if original is not None and tuple(original["xyz_world"]) == position:
            counts[f"{source}/own"] += 1
            for name, prediction in zip(names, (before, after, open_choice), strict=True):
                counts[f"{source}/{name}/own_id"] += prediction["block_id"] == original["block_id"]
        alternate = witness["alternate_evidence"]
        if alternate is None:
            continue
        counts["alternate_on_exact_coordinate"] += 1
        x, y = alternate
        block = visible.get(int(grid[y, x]))
        if block is not None and tuple(block["xyz_world"]) == position:
            counts["alternate_from_same_photographed_block"] += 1
            for name, prediction in zip(names, (before, after, open_choice), strict=True):
                counts[name + "/alternate_typed"] += prediction["block_id"] == block["block_id"]
    return counts


def score_frame(root, entry, proof, source, native_dir, previous, vocab, categories, output):
    name = entry["id"]
    rgb, owners, visible = frame(root, entry, "validation")
    truth = {tuple(b["xyz_world"]): b for b in visible.values()}
    if digest(rgb) != proof["rgb_sha256"]:
        raise ValueError("Hybrid source RGB differs from the scored RGB")
    builds = {arm: verified(source / arm / f"{name}.json", proof["builds"][arm]) for arm in HYBRID}
    witnesses = verified(source / "witnesses" / f"{name}.json", proof["evidence_sha256"])
    native = verified(native_dir / previous["build_file"], previous["build_sha256"])
    shifts = {
        NATIVE: registration({tuple(b["xyz"]) for b in native["blocks"]}, truth),
        "hybrid": registration({tuple(b["xyz"]) for b in builds["multiplier-parent"]["blocks"]}, truth),
    }
    arm_rows, cells, extras = {}, {}, {}
    for arm, build, shift, words in (
        (NATIVE, native, shifts[NATIVE], vocab[NATIVE]),
        *((label, builds[slug], shifts["hybrid"], vocab["broad" if slug == "same-crop-broad-atlas" else "hybrid"])
          for slug, label in HYBRID.items()),
    ):
        row, matched, extra, traced = grade(build, owners, visible, truth, shift, words,
                                           vocab["shared"], categories)
        if arm == NATIVE and any(row[key] != previous[key] for key in COUNTS):
            raise ValueError(f"Previously frozen V2 native outcomes changed: {name}")
        if output is not None and arm != HYBRID["multiplier-parent"]:
            slug = "v2-native" if arm == NATIVE else next(key for key, label in HYBRID.items() if label == arm)
            panel(rgb, owners, visible, traced, output / f"{name}-{slug}.png")
        arm_rows[arm] = dict(row, inference_seconds=previous["inference_seconds"] if arm == NATIVE else 0)
        cells[arm], extras[arm] = matched, extra
    pairs = {f"{a} → {b}": paired(cells[a], cells[b], extras[a], extras[b], truth) for a, b in PAIRS}
    return dict(entry, arms=arm_rows, paired=pairs, intermediate={},
                witnesses=count_witnesses(witnesses, builds, owners, visible, truth, shifts["hybrid"]),
                chart=proof["geometry"], source_crops=proof["crops"])


def markdown(report):
    yield "# Camera and texture reconstruction on realistic V2"
    yield ""
    yield "The V1 hybrid uses frozen camera and RGB material heads, predicted depth and normals, and charts found in the supplied screenshot. The three material policies use the same geometry and winning image samples. The grayscale guard and the same-crop broad atlas change names only."
    yield ""
    yield "Each hybrid image uses the maximum-overlap translation of its unfiltered multiplier build. The V2 native checkpoint uses its own independently registered build. A photographed position requires the winning source sample to depict that exact registered block. The historical hybrid material catalog contains 57 block IDs."
    yield ""
    yield "The experimental broad atlas lets 1,191 IDs compete through the original reduced retrieval beam. It ranks the same admitted crops and uses open RGB patch matching for the same fallback cases. It does not enumerate all sprites or search for additional faces."
    yield ""
    yield "Shared-vocabulary rows use the intersection of the 57-ID historical catalog and the V2 native checkpoint vocabulary. Broad-atlas OOV counts use its own catalog."
    yield ""
    for title, cohort_data in report["summary"].items():
        yield f"## {title}"
        yield ""
        yield f"{cohort_data['frames']} images from {cohort_data['families']} families."
        yield ""
        yield from arm_table(cohort_data["arms"])
        yield ""
        source = report["source_diagnostics"][title]
        yield (f"Source charts {source['charts']}, multiplier accepted {source['multiplier_applied']} times, "
               f"original chart crops {source['witnesses'].get('original', 0)}, alternate crops "
               f"{source['witnesses'].get('alternate', 0)}, and patch fallback "
               f"{source['witnesses'].get('none', 0)}.")
        yield ""
    yield "[Machine-readable tier, shape, and paired scores](summary.json)"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("root", "train", "validation", "run", "native"):
        parser.add_argument(f"--{option}", required=True, type=Path)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    tick = perf_counter()
    validation = cohort(args.root, args.validation, "validation")
    native_path = args.native / "scores.json"
    frozen_native = read(native_path)
    native_proof = {row["id"]: row["arms"][NATIVE] for row in frozen_native["validation"]["frames"]}
    panel_path = args.run / "panel.json"
    panel_record = read(panel_path)
    manifest_sha = digest(args.validation)
    if (frozen_native["validation"]["snapshot_sha256"] != manifest_sha
            or panel_record["manifest_sha256"] != manifest_sha):
        raise ValueError("Hybrid and native inputs must match the validation manifest")
    source = args.run / ("source-smoke-broad" if args.smoke else "source")
    proof_path = source / "receipt.json"
    proof = read(proof_path)
    if (proof["label_access"] or proof["complete"] == args.smoke
            or proof["rgb_panel_sha256"] != digest(panel_path)):
        raise ValueError("Missing complete source-only replay proof")
    proof_by_id = {item["id"]: item for item in proof["frames"]}
    selected = [row for row in validation if row["id"] in proof_by_id]
    if len(selected) != (3 if args.smoke else 108) or {row["id"] for row in selected} != proof_by_id.keys():
        raise ValueError("Source output membership differs")
    vocab = {NATIVE: set(frozen_native["checkpoints"][NATIVE]["vocabulary"]),
             "hybrid": set(proof["material_catalog"]), "broad": set(proof["broad_catalog"])}
    vocab["shared"] = vocab[NATIVE] & vocab["hybrid"]
    categories = catalog(args.root, validation + choose(cohort(args.root, args.train, "train"), 6))
    output = args.run / ("report-smoke" if args.smoke else "report")
    output.mkdir(exist_ok=False)
    examples = [] if args.smoke else choose(validation, 2)
    example_ids = {row["id"] for row in examples}
    rows = [
        score_frame(args.root, entry, proof_by_id[entry["id"]], source, args.native,
                    native_proof[entry["id"]], vocab, categories, output if entry["id"] in example_ids else None)
        for entry in selected
    ]
    scopes = {"All tiers": rows, **{name: [row for row in rows if row["tier"] == tier] for tier, name in TIERS.items()}}
    source_diag = {
        key: dict(charts=sum(row["chart"].get("chart_count", 0) for row in subset),
                  zero_chart_frames=sum(row["chart"].get("chart_count", 0) == 0 for row in subset),
                  foreground_failures=sum("failure" in row["chart"] for row in subset),
                  multiplier_applied=sum(row["chart"].get("ruler_applied", False) for row in subset),
                  witnesses=sum((row["witnesses"] for row in subset), Counter()),
                  crop_policy_counts=sum((Counter(row["source_crops"]) for row in subset), Counter()))
        for key, subset in scopes.items()
    }
    receipt = dict(manifest_sha256=manifest_sha, source_receipt_sha256=digest(proof_path),
                   prior_native_scores_sha256=digest(native_path), evaluator_sha256=digest(Path(__file__)),
                   registration=("Original V1 multiplier translation shared by both hybrid material arms; "
                                 "V2-native independent coordinate-overlap translation."),
                   vocabularies={key: sorted(words) for key, words in vocab.items()},
                   seconds=perf_counter()-tick, source_seconds=proof["seconds"], examples=examples,
                   source_diagnostics=source_diag, summary=reports(rows))
    (output / "scores.json").write_text(json.dumps(dict(receipt, frames=rows), indent=2) + "\n", encoding="utf-8")
    (output / "summary.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    (output / "README.md").write_text("\n".join(markdown(receipt)) + "\n", encoding="utf-8")
    print(f"Graded {len(rows)} held-out images in {receipt['seconds']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
