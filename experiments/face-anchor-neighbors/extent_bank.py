"""Measure whether a frozen archive-derived extent bank offers a usable face crop."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image

from proposals import UNIT, project, translate
from run import PANEL_SHA, PER_FRAME, SOURCE_SHA, archive, check, read, write
from source import finite_quad, grade_crop, native_xy
from training.dataset import digest, frame


ORIGINAL = "center_1x"
MIN_SIDE = 12
MIN_IN_FRAME = .75
SIDE = (np.arange(12) + .5) / 12
SAMPLE_UV = np.stack(np.meshgrid(SIDE, SIDE), axis=-1).reshape(-1, 2)


def bank():
    variants = {}
    for scale in (.5, 1, 1.5, 2, 3, 4, 5):
        variants[f"center_{scale:g}x"] = ([scale, scale], [.5, .5], [0, 0])
    variants["double_u"] = ([2, 1], [.5, .5], [0, 0])
    variants["double_v"] = ([1, 2], [.5, .5], [0, 0])
    for index, direction in enumerate("uv"):
        for sign in (-1, 1):
            offset = [0., 0.]
            offset[index] = sign * .2
            variants[f"phase_{direction}_{sign:+d}"] = ([1, 1], [.5, .5], offset)
    for scale in (2, 3, 4, 5):
        for index, corner in enumerate(UNIT):
            variants[f"corner_{index}_{scale}x"] = ([scale, scale], corner.tolist(), [0, 0])
    return variants


def propose_site(cell, size, image_size, variants):
    evidence = native_xy(cell, size, image_size)
    options = {ORIGINAL: dict(quad=cell["quad"].tolist(), status="available")}
    for name, (pitch, pivot, shift) in variants.items():
        if name == ORIGINAL:
            continue
        pivot = np.asarray(pivot)
        transform = translate(pivot + shift) @ np.diag([*pitch, 1.]) @ translate(-pivot)
        matrix = cell["matrix"] @ transform
        quad = finite_quad(matrix, [0, 0])
        if quad is None:
            options[name] = dict(status="invalid_projection")
            continue
        side = np.linalg.norm(np.roll(quad, -1, axis=0) - quad, axis=1).min()
        if side < MIN_SIDE:
            options[name] = dict(status="short_side")
            continue
        samples = project(matrix, SAMPLE_UV)
        in_frame = ((samples >= 0) & (samples < image_size)).all(axis=-1).mean()
        if in_frame < MIN_IN_FRAME:
            options[name] = dict(status="out_of_frame")
            continue
        options[name] = dict(quad=quad.tolist(), status="available")
    return dict(id=cell["selection_sha256"], chart=cell["chart"], uv=cell["uv"],
                evidence=[int(i) for i in np.floor(evidence)], options=options)


def code_hashes():
    return {name: digest(Path(__file__).with_name(name)) for name in
            ("extent_bank.py", "source.py", "run.py", "proposals.py", "measure.py")}


def source_phase(args, panel, archived):
    start = perf_counter()
    source_entries = {row["id"]: row for row in archived["frames"]}
    charts = args.charts or Path(archived["paths"]["charts"])
    builds = args.builds or Path(archived["paths"]["builds"])
    (args.out / "source").mkdir(parents=True, exist_ok=False)
    variants = bank()
    receipt = dict(panel_sha256=PANEL_SHA, parent_source_sha256=SOURCE_SHA,
                   label_access=False, prefix=args.prefix, code_sha256=code_hashes(),
                   settings=dict(variants=variants, min_side=MIN_SIDE, min_in_frame=MIN_IN_FRAME,
                                 source_hash_cells_per_frame=PER_FRAME), device="CPU", frames=[])
    for entry in panel["frames"][:args.prefix]:
        name = entry["id"]
        if entry["split"] not in {"train", "validation"} or name != Path(name).name:
            raise ValueError("Expected pinned nonsealed RGB ID")
        saved = source_entries[name]
        evidence_size, cells = archive(entry, saved, args.material, charts, builds)
        rgb = check(args.dataset / "frames" / name / "rgb.png", saved["rgb_sha256"])
        with Image.open(rgb) as image:
            image_size = np.asarray(image.size)
        screened = sorted(cells, key=lambda row: row["selection_sha256"])[:PER_FRAME]
        sites = [propose_site(site, evidence_size, image_size, variants) for site in screened]
        path = args.out / "source" / f"{name}.json"
        write(path, dict(frame=name, rgb_sha256=saved["rgb_sha256"], sites=sites))
        receipt["frames"].append(dict(id=name, source_sha256=digest(path), rgb_sha256=saved["rgb_sha256"]))
    receipt["seconds"] = perf_counter() - start
    write(args.out / "source-receipt.json", receipt)


def site_stratum(original):
    if original["status"] != "measured":
        return "unassessable"
    if original["area_ratio"] < .5 and original["visible_coverage"] < .5 and original["ownership"] >= .75:
        return "undersized"
    if original["qualified"]:
        return "qualified_baseline"
    return "other_unqualified"


def grade_phase(args, panel):
    start = perf_counter()
    receipt_path = args.out / "source-receipt.json"
    receipt = read(receipt_path)
    if receipt["label_access"] or receipt["panel_sha256"] != PANEL_SHA or receipt["code_sha256"] != code_hashes():
        raise ValueError("Expected the original bank source phase")
    manifest = {row["id"]: row for row in panel["frames"]}
    frames = []
    for entry in receipt["frames"]:
        name = entry["id"]
        frozen = read(check(args.out / "source" / f"{name}.json", entry["source_sha256"]))
        image, owners, _ = frame(args.dataset, manifest[name], manifest[name]["split"])
        labels = read(image.with_name("labels.json"))
        faces = {face["id"]: face for face in labels["faces"]}
        blocks = {block["id"]: block for block in labels["blocks"]}
        sites = []
        for site in frozen["sites"]:
            grades = {variant: (grade_crop(dict(quad=row["quad"], evidence=site["evidence"]), owners, faces, blocks)
                                if row["status"] == "available" else dict(status=row["status"]))
                      for variant, row in site["options"].items()}
            sites.append({"id": site["id"], "chart": site["chart"], "uv": site["uv"],
                          "stratum": site_stratum(grades[ORIGINAL]), "grades": grades})
        frames.append(dict(id=name, family=manifest[name]["family"], layout=manifest[name]["layout"], sites=sites))
    write(args.out / "grades.json", frames)
    write(args.out / "summary.json", dict(source_receipt_sha256=digest(receipt_path), seconds=perf_counter() - start,
                                        summary=summarize(frames)))


def summarize(frames):
    result = defaultdict(Counter)
    kinds = defaultdict(Counter)
    examples = defaultdict(list)
    for frame_row in frames:
        for site in frame_row["sites"]:
            stratum = site["stratum"]
            original = site["grades"][ORIGINAL]
            winners = [key for key, row in site["grades"].items() if row.get("qualified")]
            kinds[stratum].update(row["status"] for row in site["grades"].values())
            row = result[stratum]
            row["sites"] += 1
            row["original_qualified"] += original.get("qualified", False)
            row["any_offered_qualified"] += bool(winners)
            if winners and not original.get("qualified", False):
                examples[stratum].append(dict(frame=frame_row["id"], family=frame_row["family"],
                                              chart=site["chart"], uv=site["uv"], qualifying_variants=winners))
    return dict(frames=len(frames), families=len({row["family"] for row in frames}),
                layouts=len({row["layout"] for row in frames}), strata={key: dict(value) | dict(
                    proposal_status=dict(kinds[key]), recovered_sites=examples[key],
                    recovered_families=len({row["family"] for row in examples[key]}))
                    for key, value in result.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("source", "grade"))
    for name in ("dataset", "panel", "out"):
        parser.add_argument("--" + name, required=True, type=Path)
    for name in ("material", "charts", "builds"):
        parser.add_argument("--" + name, type=Path)
    parser.add_argument("--prefix", type=int)
    args = parser.parse_args()
    panel = read(check(args.panel, PANEL_SHA))
    if args.phase == "source":
        if args.material is None:
            parser.error("--material is required for source phase")
        archived = read(check(args.material / "source-receipt.json", SOURCE_SHA))
        source_phase(args, panel, archived)
    else:
        grade_phase(args, panel)


if __name__ == "__main__":
    main()
