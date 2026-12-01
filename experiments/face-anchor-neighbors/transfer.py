"""Replay the frozen neighbor ranker on family-disjoint archived source anchors."""

import argparse
from collections import Counter
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image

from measure import align, grade, is_complete, reference_neighbors
from proposals import UNIT, homography, project, propose, valid_quad
from run import PANEL_SHA, archive, check, read, write
from source import choose_seeds, grade_crop, native_xy
from training.dataset import digest, frame
from verify_neighbors import ARMS, BUDGETS, STRIDE, classify, score_frame


MODEL_HASHES = {
    "depth": "fcf51f1b230362b28690bb9d1809bf0431f29cad20534e3f589bd7285547f20d",
    "normal": "24eacb5dc7a2c54c7bc98f7de085ffbed79ad006ea5b664c2c2cdc02ff3a52f0",
}
PANELS = {
    "material-fresh": (
        "7892dad9da056e8c21afa7290b2c4f3cccd2d925da952c17b0bb465e4138f4cc",
        "38f7abe948198051ea866f06146583e751719bfe5b8390bf9ec1f0d6b9743849",
        "5310a6e81279e9d682e7677c18f56d8568dd0ae420ff89c722c82b23ab31779e",
    ),
    "flat-confirm-material": (
        "964ab7b1ff581e1dab854fe29885bf1295caaf08fff5e64ea2669c849958e7ef",
        "e528b50a9fb6af0a364921420034771b5491ff339469278d6fca961c12929757",
        "d94e2fbc4a0aaa9be8dde903f181a565b85ec76667dee13277d73dd7a993ef0f",
    ),
}


def code_hashes():
    return {name: digest(Path(__file__).with_name(name)) for name in
            ("transfer.py", "verify_neighbors.py", "source.py", "measure.py", "proposals.py", "run.py")}


def freeze_manifest(base):
    parent = read(check(base / "product-camera-texture-36" / "panel.json", PANEL_SHA))
    excluded = {entry["family"] for entry in parent["frames"]}
    roster = []
    contexts = {}
    for arm, (panel_sha, archive_sha, cache_sha) in PANELS.items():
        directory = base / "product-pattern-and-openings-36" / arm
        archived = read(check(directory / "source-receipt.json", archive_sha))
        charts = Path(archived["paths"]["charts"])
        builds = Path(archived["paths"]["builds"])
        cache = read(check(charts / "receipt.json", cache_sha))
        panel = read(check(Path(archived["paths"]["panel"]), panel_sha))
        if (not archived["complete"] or archived["label_access"] or not cache["complete"]
                or archived["panel_sha256"] != panel_sha or cache["snapshot_sha256"] != panel_sha
                or cache["model_sha256"] != MODEL_HASHES or panel["plan_sha256"] != parent["plan_sha256"]):
            raise ValueError(f"Unexpected frozen producer or panel: {arm}")
        sources = {row["id"]: row for row in archived["frames"]}
        fields = {row["id"]: row for row in cache["frames"]}
        entries = [entry for entry in panel["frames"] if entry["family"] not in excluded]
        if len(entries) != 8 or len({entry["family"] for entry in entries}) != 8:
            raise ValueError(f"Expected eight distinct new families: {arm}")
        for entry in entries:
            name = entry["id"]
            if entry["split"] not in {"train", "validation"} or Path(name).name != name:
                raise ValueError(f"Expected nonsealed development ID: {name}")
            source, field = sources[name], fields[name]
            if (source["rgb_sha256"], source["fields_sha256"], source["chart_sha256"]) != (
                    field["rgb_sha256"], field["field_sha256"], field["charts_sha256"]):
                raise ValueError(f"Field provenance mismatch: {name}")
            roster.append(dict(arm=arm, entry=entry, archived=source))
        contexts[arm] = dict(directory=directory, charts=charts, builds=builds)
    entries = [row["entry"] for row in roster]
    if (len({entry["layout"] for entry in entries}) != 16
            or len({entry["family"] for entry in entries}) != 8):
        raise ValueError("Expected different layouts paired within the same eight families")
    return dict(parent_panel_sha256=PANEL_SHA, dataset_plan_sha256=parent["plan_sha256"],
                inputs=PANELS, model_sha256=MODEL_HASHES, frames=roster), contexts


def load_rgb_fields(dataset, row, context):
    name = row["entry"]["id"]
    archived = row["archived"]
    rgb_path = check(dataset / "frames" / name / "rgb.png", row["entry"]["files"]["rgb.png"])
    if archived["rgb_sha256"] != row["entry"]["files"]["rgb.png"]:
        raise ValueError(f"Archive and frame RGB disagree: {name}")
    with Image.open(rgb_path) as image, np.load(
            check(context["charts"] / f"{name}.npz", archived["fields_sha256"]), allow_pickle=False) as field:
        rgb, depth, normals = np.asarray(image.convert("RGB")), field["depth"], field["normal"]
    if rgb.shape[:2] != tuple(STRIDE * value for value in depth.shape) or normals.shape != (*depth.shape, 3):
        raise ValueError(f"Cached field/image size mismatch: {name}")
    return rgb, depth, normals


def rank_input(rgb, depth, normals, quad, observed_slots):
    """Adapt either input chart to the frozen ranker's single-grid interface."""
    grid = homography(UNIT, np.asarray(quad))
    rows = propose(rgb, grid)
    observed = [{"offset": row["offset"], "archived": True}
                for row in rows if tuple(row["offset"]) in observed_slots]
    return score_frame(dict(oracle_input_quad=quad, arms={
        "exact_unit_quad": rows, "archived_chart_observed": observed}), depth, normals)


def source_frame(dataset, row, context):
    entry = row["entry"]
    size, cells = archive(entry, row["archived"], **context)
    rgb, depth, normals = load_rgb_fields(dataset, row, context)
    image_size = np.array(rgb.shape[1::-1])
    seeds, _ = choose_seeds(cells, depth, size, image_size)
    result = dict(id=entry["id"], archived_cells=len(cells), status="no_source_seed")
    if not (seed := seeds.get("strongest_anywhere")):
        return result
    witnessed = [np.floor(native_xy(cell, size, image_size)).astype(int).tolist() for cell in cells]
    evidence = np.floor(native_xy(seed, size, image_size)).astype(int).tolist()
    observed_slots = {tuple(np.asarray(cell["uv"]) - seed["uv"]) for cell in cells
                      if cell["chart"] == seed["chart"]}
    quad = project(seed["matrix"], UNIT).tolist()
    ranked = rank_input(rgb, depth, normals, quad, observed_slots)
    return result | dict(status="ranked", chart=seed["chart"], uv=seed["uv"], evidence=evidence,
                         archived_evidence=witnessed, anchor_quad=quad, ranking=ranked)


def artifact(out, phase, name):
    return out / phase / f"{name}.json"


def source_phase(args):
    start = perf_counter()
    manifest, contexts = freeze_manifest(args.base)
    (args.out / "source").mkdir(parents=True, exist_ok=False)
    manifest_path = args.out / "transfer-manifest.json"
    write(manifest_path, manifest)
    artifacts = {}
    for row in manifest["frames"][:args.smoke_prefix]:
        result = source_frame(args.dataset, row, contexts[row["arm"]])
        path = artifact(args.out, "source", result["id"])
        write(path, result)
        artifacts[result["id"]] = digest(path)
        print(f"source {result['id']}: {result['status']}", flush=True)
    write(args.out / "source-receipt.json", dict(manifest_sha256=digest(manifest_path), code_sha256=code_hashes(),
                                               label_access=False, source_anchor="strongest_anywhere original quad",
                                               budgets=BUDGETS, device="CPU", smoke_prefix=args.smoke_prefix,
                                               artifacts=artifacts, seconds=perf_counter() - start))


def frozen_source(args):
    receipt_path = args.out / "source-receipt.json"
    receipt = read(receipt_path)
    if receipt["label_access"] or receipt["code_sha256"] != code_hashes():
        raise ValueError("Expected unmodified frozen source pass")
    manifest = read(check(args.out / "transfer-manifest.json", receipt["manifest_sha256"]))
    expected = [row["entry"]["id"] for row in manifest["frames"][:receipt["smoke_prefix"]]]
    if list(receipt["artifacts"]) != expected:
        raise ValueError("Source pass does not cover frozen roster")
    return manifest, receipt


def truth(dataset, entry):
    rgb, owners, _ = frame(dataset, entry, entry["split"])
    labels = read(rgb.with_name("labels.json"))
    return owners, {row["id"]: row for row in labels["faces"]}, {row["id"]: row for row in labels["blocks"]}


def anchor_reference(frozen, owners, faces, blocks):
    x, y = frozen["evidence"]
    face = faces.get(int(owners[y, x]))
    if face is None:
        return "background_evidence", None
    if blocks[face["block"]]["geometry_kind"] != "full_cube":
        return "non_cube_evidence", None
    quad = np.asarray(face["corners_px"])
    if not valid_quad(quad):
        return "invalid_reference_quad", None
    return ("exact_available" if is_complete(face, 12) else "incomplete_or_short_reference_quad"), face


def exact_phase(args):
    start = perf_counter()
    manifest, receipt = frozen_source(args)
    expected, contexts = freeze_manifest(args.base)
    if json.loads(json.dumps(expected)) != manifest:
        raise ValueError("Frozen manifest differs from pinned inputs")
    (args.out / "exact").mkdir(exist_ok=False)
    artifacts = {}
    for row in manifest["frames"][:receipt["smoke_prefix"]]:
        entry = row["entry"]
        name = entry["id"]
        frozen = read(check(artifact(args.out, "source", name), receipt["artifacts"][name]))
        result = dict(id=name, status="no_source_seed")
        if frozen["status"] == "ranked":
            status, face = anchor_reference(frozen, *truth(args.dataset, entry))
            result["status"] = status
            if status == "exact_available":
                quad = align(np.asarray(face["corners_px"]), np.asarray(frozen["anchor_quad"])).tolist()
                rgb, depth, normals = load_rgb_fields(args.dataset, row, contexts[row["arm"]])
                archived = set(map(tuple, frozen["ranking"]["archived_offsets"]))
                result.update(anchor_face=face["id"], anchor_quad=quad,
                              ranking=rank_input(rgb, depth, normals, quad, archived))
        path = artifact(args.out, "exact", name)
        write(path, result)
        artifacts[name] = digest(path)
        print(f"same-site exact {name}: {result['status']}", flush=True)
    write(args.out / "exact-receipt.json", dict(
        source_receipt_sha256=digest(args.out / "source-receipt.json"), code_sha256=code_hashes(),
        oracle_anchor_only=True, artifacts=artifacts, seconds=perf_counter() - start))


def graded_candidates(ranking, owners, anchor, targets, faces, blocks):
    rows = [dict(row, status="valid") for row in ranking["candidates"] if row["status"] == "eligible"]
    return {tuple(row["offset"]): row for row in grade(rows, owners, anchor, targets, faces, blocks)}


def outcomes(ranking, candidates, novel, ranker, count, requested):
    offsets = ranking["ranking"][ranker][:count] if ranking else []
    if candidates is None:
        return Counter(emitted=len(offsets), ungraded=len(offsets), unused=requested - len(offsets))
    selected = [candidates[tuple(offset)] for offset in offsets]
    result = classify(selected, novel, set())
    del result["distinct_owners_absent_from_preserved_proposals"]
    result["correct_slot_qualified"] = sum(row.get("unique_qualified", False)
                                          and row["intended_face"] == row["matched_face"] for row in selected)
    result["unused"] = requested - len(selected)
    result["ungraded"] = 0
    return result


def tally(totals, prefix, ranking, candidates, novel, counts):
    for arm in ARMS:
        for budget in BUDGETS:
            result = outcomes(ranking, candidates, novel, arm, counts[budget], budget)
            totals[prefix][arm][budget].update(result)


def grade_phase(args):
    start = perf_counter()
    manifest, source = frozen_source(args)
    exact_path = args.out / "exact-receipt.json"
    rescue = read(exact_path)
    if (not rescue["oracle_anchor_only"] or rescue["code_sha256"] != code_hashes()
            or rescue["source_receipt_sha256"] != digest(args.out / "source-receipt.json")
            or list(rescue["artifacts"]) != list(source["artifacts"])):
        raise ValueError("Missing or mismatched same-site exact pass")
    totals = {phase: {arm: {budget: Counter() for budget in BUDGETS} for arm in ARMS}
              for phase in ("all_source", "paired_source", "paired_exact")}
    availability, strata, rows = Counter(), Counter(), []
    for row in manifest["frames"][:source["smoke_prefix"]]:
        entry = row["entry"]
        name = entry["id"]
        frozen = read(check(artifact(args.out, "source", name), source["artifacts"][name]))
        exact = read(check(artifact(args.out, "exact", name), rescue["artifacts"][name]))
        availability[exact["status"]] += 1
        result = dict(id=name, family=entry["family"], layout=entry["layout"], split=entry["split"],
                      status=exact["status"], archived_cells=frozen["archived_cells"])
        source_rank = frozen.get("ranking")
        exact_rank = exact.get("ranking")
        source_candidates = None
        anchor = None
        novel = set()
        if source_rank is not None:
            owners, faces, blocks = truth(args.dataset, entry)
            status, anchor = anchor_reference(frozen, owners, faces, blocks)
            if status != exact["status"]:
                raise ValueError(f"Reference anchor status changed: {name}")
            seed_extent = grade_crop(dict(evidence=frozen["evidence"], quad=frozen["anchor_quad"]),
                                     owners, faces, blocks)
            strata["seed/" + seed_extent["status"]] += 1
            strata["seed/qualified"] += bool(seed_extent.get("qualified"))
            result["seed_extent"] = seed_extent
            if anchor is not None:
                aligned = align(np.asarray(anchor["corners_px"]), np.asarray(frozen["anchor_quad"]))
                targets = reference_neighbors(anchor, aligned, faces, blocks)
                archived_owners = {int(owners[y, x]) for x, y in frozen["archived_evidence"]
                                   if 0 <= x < owners.shape[1] and 0 <= y < owners.shape[0]}
                novel = set(targets.values()) - archived_owners
                source_candidates = graded_candidates(source_rank, owners, anchor, targets, faces, blocks)
            result.update(source_eligible=len(source_rank["ranking"]["rgb_geometry"]),
                          archived_slots=len(source_rank["archived_offsets"]))
        tally(totals, "all_source", source_rank, source_candidates, novel, {k: k for k in BUDGETS})
        if exact_rank is not None:
            if anchor is None or exact["anchor_face"] != anchor["id"] or not np.array_equal(exact["anchor_quad"], aligned):
                raise ValueError(f"Exact anchor is not the same frozen evidence owner: {name}")
            if set(map(tuple, exact_rank["archived_offsets"])) != set(map(tuple, source_rank["archived_offsets"])):
                raise ValueError(f"Observed slot exclusion changed: {name}")
            exact_candidates = graded_candidates(exact_rank, owners, anchor, targets, faces, blocks)
            common = source_candidates.keys() & exact_candidates.keys()
            limits = {k: min(k, len(source_candidates), len(exact_candidates)) for k in BUDGETS}
            tally(totals, "paired_source", source_rank, source_candidates, novel, limits)
            tally(totals, "paired_exact", exact_rank, exact_candidates, novel, limits)
            result.update(exact_eligible=len(exact_candidates), common_eligible_offsets=len(common))
        rows.append(result)
    write(args.out / "grades.json", rows)
    write(args.out / "summary.json", dict(
        manifest_sha256=source["manifest_sha256"], source_receipt_sha256=digest(args.out / "source-receipt.json"),
        exact_receipt_sha256=digest(exact_path), code_sha256=code_hashes(), model_sha256=MODEL_HASHES,
        intended_frames=len(manifest["frames"]), evaluated_frames=len(rows),
        families=len({row["family"] for row in rows}), anchor_availability=availability,
        source_seed=strata, fixed_budgets=totals, frames=rows,
        device="CPU", seconds=perf_counter() - start))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("source", "exact", "grade"))
    for name in ("base", "dataset", "out"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--smoke-prefix", type=int)
    args = parser.parse_args()
    {"source": source_phase, "exact": exact_phase, "grade": grade_phase}[args.phase](args)


if __name__ == "__main__":
    main()
