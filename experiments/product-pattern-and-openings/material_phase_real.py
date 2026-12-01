"""Test bounded UV phase search on the frozen real screenshot chart crops."""

import argparse
from collections import Counter, defaultdict
import gzip
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image

from material_grade import record_counts
from material_rank import (GRID, LUMA, PATTERN_RERANK_SPRITES, TEXTURED_THRESHOLD, PatternAtlas,
                           describe, exposure_error, opponent, spatial_rgb)
from material_track import OUT, check, read, write

from evaluation.training_report import trace
from training.dataset import digest, frame


OFFSETS = sorted(((y, x) for y in range(-2, 3) for x in range(-2, 3)),
                 key=lambda pair: (abs(pair[0]) + abs(pair[1]), pair))
SIZE = GRID**2
MIN_TRAIN_TILES = 2
PHASE_L1 = np.array([abs(y) + abs(x) for y, x in OFFSETS], dtype=np.float32)
RGB_SHIFT_FEE = .00025
PATTERN_SHIFT_FEE = .0125
RGB = "rgb"
FACTOR = "pattern_chroma"


class PhaseBank:
    def __init__(self, atlas):
        self.atlas = atlas
        self.ids = atlas.closed
        count = len(self.ids)
        base = atlas.base.templates[self.ids].reshape(count, 8, GRID, GRID, 4)
        self.templates = np.stack([np.roll(base, shift, axis=(2, 3)) for shift in OFFSETS]).reshape(-1, 8, SIZE, 4)
        self.gray = self.templates[..., :3] @ LUMA
        self.chroma = opponent(self.templates[..., :3], self.gray)
        self.index = np.arange(len(self.templates))

    def crop(self, samples, mask):
        descriptor = describe(samples)
        pinned = self.atlas.base.descriptors[self.ids]
        rough = exposure_error((descriptor**2).sum(), pinned @ descriptor,
                               self.atlas.base.energy[self.ids], len(descriptor))
        allowed = self.templates[..., mask, :]
        alpha = allowed[..., 3]
        rgb = spatial_rgb(samples, allowed[..., :3], alpha, np.tile(rough, len(OFFSETS)))
        luma = samples @ LUMA
        chroma = opponent(samples, luma)
        pattern, color = PatternAtlas.factor_errors(self, self.index, mask, alpha, luma, chroma)
        alpha_cost = .50 * (1 - alpha.mean(-1))
        pattern += alpha_cost
        color += .20 * alpha_cost
        dims = (len(OFFSETS), len(self.ids), 8)
        return dict(rgb=rgb.reshape(dims), pattern=pattern.reshape(dims), color=color.reshape(dims),
                    textured=luma.std() >= TEXTURED_THRESHOLD)

    def rank_rgb(self, rgb, phase=None):
        if phase is not None:
            data = rgb[phase]
            indices = np.full(data.shape, phase, dtype=np.int16)
        else:
            adjusted = rgb + RGB_SHIFT_FEE * PHASE_L1[:, None, None]
            indices = adjusted.argmin(0)
            data = np.take_along_axis(adjusted, indices[None], axis=0)[0]
        result = self.atlas.combine(data, self.ids, "atlas_closed")
        sprite, variant = result["sprite"][0]
        result["offset"] = OFFSETS[indices[np.searchsorted(self.ids, sprite), variant]]
        return result

    def rank_factor(self, values, phase=None):
        pattern = values["pattern"]
        color = values["color"]
        if not values["textured"]:
            phase = 0
            result = self.atlas.combine(color[0], self.ids, "atlas_closed")
            result["offset"] = OFFSETS[phase]
            return result
        if phase is None:
            cost = pattern + PATTERN_SHIFT_FEE * PHASE_L1[:, None, None]
            selected = cost.transpose(1, 0, 2).reshape(len(self.ids), -1).argmin(-1)
            chosen_phase, orientation = np.divmod(selected, 8)
        else:
            cost = pattern
            chosen_phase = np.full(len(self.ids), phase, dtype=np.int16)
            orientation = cost[phase].argmin(-1)
        rows = np.arange(len(self.ids))
        best = cost[chosen_phase, rows, orientation]
        finalists = np.argsort(best, kind="stable")[:PATTERN_RERANK_SPRITES]
        ph, rot = chosen_phase[finalists], orientation[finalists]
        mixed = np.full((len(finalists), 8), np.inf, dtype=np.float32)
        mixed[np.arange(len(finalists)), rot] = best[finalists] + 4 * color[ph, finalists, rot]
        result = self.atlas.combine(mixed, self.ids[finalists], "atlas_closed")
        sprite, _ = result["sprite"][0]
        result["offset"] = OFFSETS[chosen_phase[np.searchsorted(self.ids, sprite)]]
        return result


def chart_split(chart, uv):
    identity = f"{chart}/{uv[0]}/{uv[1]}".encode("utf-8")
    return sha256(identity).digest()[0] % 2


def phase_profiles(values):
    axes = (1, 2)
    rgb = values["rgb"].min(axes)
    pattern = values["pattern"].min(axes)
    return {RGB: rgb - rgb[0], FACTOR: pattern - pattern[0]}


def pick_chart_phase(rows, kind, output_half):
    """Fit a shared phase using only disjoint chart cells of the opposite split."""
    cross = [row["profile"][kind] for row in rows if row["half"] != output_half and row["textured"]]
    if len(cross) < MIN_TRAIN_TILES:
        return 0, len(cross)
    penalty = (RGB_SHIFT_FEE if kind == RGB else PATTERN_SHIFT_FEE) * PHASE_L1
    return int((np.median(cross, axis=0) + penalty).argmin()), len(cross)


def source_frame(run, entry, frozen, bank):
    name = entry["id"]
    material = run / "source" / (name + ".json.gz")
    check(material, entry["source_rankings_sha256"])
    with gzip.open(material, "rt", encoding="utf-8") as fp:
        original = [json.loads(line) for line in fp]
    sample_path = run / "source" / (name + ".npz")
    check(sample_path, entry["sample_coordinates_sha256"])
    with np.load(sample_path, allow_pickle=False) as maps:
        xy = maps["xy"]
    photo_path = Path(frozen["paths"]["root"]) / "frames" / name / "rgb.png"
    check(photo_path, entry["rgb_sha256"])
    with Image.open(photo_path) as photo:
        rgb = np.asarray(photo.convert("RGB"), dtype=np.float32) / 255
    groups = defaultdict(list)
    cells = {}
    for index, record in enumerate(original):
        chart = record.get("chart")
        if chart is None:
            continue
        chart_id = chart["id"]
        uv = chart["uv"]
        key = chart_id, tuple(uv)
        if key in cells:
            cells[key]["index"].append(index)
            continue
        close = chart["full"]["matches"]["closed"]
        locations = xy[index]
        valid = (locations >= 0).all(-1)
        x, y = locations[valid].T
        work = bank.crop(rgb[y, x], valid)
        fixed_rgb = bank.rank_rgb(work["rgb"], phase=0)
        fixed_factor = bank.rank_factor(work, phase=0)
        if any(new["top"] != close[arm]["top"] for new, arm in (
                (fixed_rgb, "rgb_common"), (fixed_factor, "pattern_then_chroma"))):
            raise ValueError(f"Zero-phase arm did not replay the frozen full crop exactly: {name}/{key}")
        cell = dict(index=[index], chart=chart_id, uv=uv, half=chart_split(chart_id, uv),
                    textured=bool(work["textured"]), profile=phase_profiles(work), work=work,
                    ranking={"rgb_fixed": fixed_rgb, "pattern_chroma_fixed": fixed_factor,
                             "rgb_per_crop": bank.rank_rgb(work["rgb"]), "pattern_chroma_per_crop": bank.rank_factor(work)})
        groups[chart_id].append(cell)
        cells[key] = cell

    rows = []
    for chart_cells in groups.values():
        chart_phase = {(kind, phase): pick_chart_phase(chart_cells, kind, phase)
                       for phase in (0, 1) for kind in (RGB, FACTOR)}
        for cell in chart_cells:
            phase_rgb, rgb_fit = chart_phase[RGB, cell["half"]]
            phase_factor, pattern_fit = chart_phase[FACTOR, cell["half"]]
            work = cell["work"]
            cell["ranking"]["rgb_crossfit"] = bank.rank_rgb(work["rgb"], phase=phase_rgb)
            cell["ranking"]["pattern_chroma_crossfit"] = bank.rank_factor(work, phase=phase_factor)
            rows.append(dict(chart=cell["chart"], uv=cell["uv"], index=cell["index"], textured=cell["textured"],
                             fit_support={"rgb": rgb_fit, "pattern_chroma": pattern_fit},
                             ranking=cell["ranking"]))
    return rows


def sources(args, frozen):
    started = perf_counter()
    atlas = PatternAtlas(Path(frozen["paths"]["atlas"]), frozen["learned_vocabulary"])
    if atlas.base.receipt != frozen["atlas"] or atlas.assets != frozen["atlas_assets"]:
        raise ValueError("Phase comparison must reuse the exact frozen atlas")
    bank = PhaseBank(atlas)
    (args.out / "source").mkdir(parents=True, exist_ok=False)
    inputs = frozen["frames"]
    if args.prefix is not None:
        inputs = inputs[:args.prefix]
    updated = []
    for row in inputs:
        start = perf_counter()
        data = source_frame(args.run, row, frozen, bank)
        target = args.out / "source" / (row["id"] + ".json.gz")
        with gzip.open(target, "wt", encoding="utf-8", compresslevel=3) as output:
            for cell in data:
                output.write(json.dumps(cell, separators=(",", ":"), allow_nan=False) + "\n")
        updated.append(dict(id=row["id"], distinct_cells=len(data), source_rankings_sha256=digest(target),
                            seconds=perf_counter() - start))
        if sum(len(cell["index"]) for cell in data) != row["chart_covered"]:
            raise ValueError("Phase experiment changed scored chart-covered rows")
        print(f"{len(updated)}/{len(inputs)} {row['id']}: {len(data)} source crops, {updated[-1]['seconds']:.1f}s", flush=True)
    write(args.out / "source-receipt.json", dict(
        complete=not args.prefix, label_access=False, fixed_source_receipt_sha256=digest(args.run / "source-receipt.json"),
        code_sha256=digest(Path(__file__)), offsets=OFFSETS, rgb_shift_fee=RGB_SHIFT_FEE,
        pattern_shift_fee=PATTERN_SHIFT_FEE, min_train_tiles=MIN_TRAIN_TILES,
        crossfit="Split unique chart cells by a fixed hash of chart ID and UV. Fit one phase per chart, separately for RGB "
                 "and pattern, using the median minimum cost on textured cells of the opposite half; fall back to zero "
                 "if fewer than two textured training cells or a flat pattern query. Both halves are scored.",
        elapsed_seconds=perf_counter() - started, frames=updated))


def score_phase(args, entry, frozen, frames, base_scores, phases):
    name = entry["id"]
    path = args.out / "source" / (name + ".json.gz")
    check(path, phases["source_rankings_sha256"])
    phase_by_index = {}
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            for index in row["index"]:
                phase_by_index[index] = row
    build_path = Path(frozen["paths"]["builds"]) / (name + ".json")
    check(build_path, frames["adjacency_build_sha256"])
    build = read(build_path)
    _, owners, visible = frame(Path(frozen["paths"]["root"]), entry, entry["split"])
    evidence = trace(build, owners, visible, base_scores["registration"])
    truth = {tuple(block["xyz_world"]): block["block_id"] for block in visible.values()}
    counters = defaultdict(Counter)
    statistics = defaultdict(Counter)
    for index, (point, (photographed, base)) in enumerate(evidence.items()):
        expected = truth.get(point)
        if expected is None:
            continue
        arms = {"learned_winner": [base]}
        phase = phase_by_index.get(index)
        if phase:
            arms.update({name: data["top"] for name, data in phase["ranking"].items()})
            cohorts = ["chart_coordinate"]
            if photographed:
                cohorts += ["chart_owned", "chart_owned/" + ("textured" if phase["textured"] else "flat")]
            if phase["fit_support"]["pattern_chroma"] >= MIN_TRAIN_TILES:
                cohorts.append("chart_crossfit_coordinate")
                if photographed:
                    cohorts.append("chart_crossfit_owned")
            for context in cohorts:
                record_counts(counters[context], expected, arms, "rgb_fixed")
                record_counts(counters[context + "/paired_factor"], expected, arms, "pattern_chroma_fixed")
                for arm, data in phase["ranking"].items():
                    statistics[context][arm + "/shifted"] += tuple(data["offset"]) != (0, 0)
        else:
            arms.update({method: [base] for method in ("rgb_fixed", "rgb_per_crop", "rgb_crossfit",
                                                       "pattern_chroma_fixed", "pattern_chroma_per_crop", "pattern_chroma_crossfit")})
        record_counts(counters["coordinate"], expected, arms, "learned_winner")
        if photographed:
            record_counts(counters["owned"], expected, arms, "learned_winner")
    if counters["coordinate"]["sample"] != base_scores["placement"]["correct"]:
        raise ValueError("Phase comparison changed placement evaluation")
    return dict(id=entry["id"], fit_family_overlap=base_scores["fit_family_overlap"],
                counts=counters, shifts=statistics, placement=base_scores["placement"])


def grade(args, frozen):
    started = perf_counter()
    phase_receipt = args.out / "source-receipt.json"
    phases = read(phase_receipt)
    if not phases["complete"] or phases["label_access"]:
        raise ValueError("Freeze all phase predictions before evaluation")
    check(args.run / "source-receipt.json", phases["fixed_source_receipt_sha256"])
    base_scores_path = args.run / "scores.json"
    base_scores = read(base_scores_path)
    check(args.run / "source-receipt.json", base_scores["source_receipt_sha256"])
    manifest = Path(frozen["paths"]["panel"])
    check(manifest, frozen["panel_sha256"])
    by_id = {key: {row["id"]: row for row in records} for key, records in (
        ("phase", phases["frames"]), ("source", frozen["frames"]), ("scores", base_scores["frames"]))}
    summaries = {}
    rows = [score_phase(args, entry, frozen, by_id["source"][entry["id"]],
                        by_id["scores"][entry["id"]], by_id["phase"][entry["id"]])
            for entry in read(manifest)["frames"]]
    for group, pool in (("all", rows), ("fit_disjoint", [row for row in rows if not row["fit_family_overlap"]])):
        counts = defaultdict(Counter)
        statistics = defaultdict(Counter)
        facts = Counter()
        for row in pool:
            for context, values in row["counts"].items():
                counts[context].update(values)
            for context, values in row["shifts"].items():
                statistics[context].update(values)
            facts.update(row["placement"])
        summaries[group] = dict(frames=len(pool), counts=counts, chosen_nonzero_phase=statistics, placement=facts)
    write(args.out / "scores.json", dict(scores_source_sha256=digest(base_scores_path),
                                        source_phase_sha256=digest(phase_receipt), frames=rows,
                                        summaries=summaries, score_seconds=perf_counter() - started))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("source", "grade"))
    parser.add_argument("--run", type=Path, default=OUT)
    parser.add_argument("--out", type=Path, default=OUT.with_name("material-phase"))
    parser.add_argument("--prefix", type=int)
    args = parser.parse_args()
    frozen = read(args.run / "source-receipt.json")
    if not frozen["complete"] or frozen["label_access"]:
        raise ValueError("Expected frozen source-only chart material inputs")
    if args.action == "grade" and args.prefix is not None:
        parser.error("Only source smoke supports a prefix")
    (sources if args.action == "source" else grade)(args, frozen)


if __name__ == "__main__":
    main()
