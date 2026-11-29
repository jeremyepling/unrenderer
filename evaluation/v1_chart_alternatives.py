"""Collect distinct archived Appearance Grid texture offers on unchanged source walls."""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter

from PIL import Image


LEGACY_REVISION = "fb1c5e76d3ac0a51cbe00b277de9b51a19db17e9"
ATLAS_SHA256 = "f33529ac90984827e82bf8720d8bd122e11f1386fb6c49a70379437a3c4c54a2"
BANKS = ((False, "independent-texture-fold"), (True, "local-texture-anchors"))
DISTINCT_PIXELS = 2
DISTINCT_FRACTION = .10


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def check(path, expected):
    if digest(path) != expected:
        raise ValueError(f"Archived artifact differs: {path}")


def json_value(value):
    if hasattr(value, "tolist"):
        return value.tolist()
    raise TypeError(f"Cannot serialize {type(value).__name__}")


def eligible(option):
    # Same score and proof floors as the archived selector.
    proof = option["proof"]
    return (option["score"] >= .12 and proof.get("verified", 0) >= max(4, .30 * proof.get("tested", 0))
            and proof.get("verified_span_fraction", 0) >= .35)


def exportable(chart):
    exported = chart.get("export_uv")
    allowed = set(map(tuple, exported)) if exported is not None else None
    return [cell for cell in chart["cells"] if allowed is None or (cell["u"], cell["v"]) in allowed]


def take_distinct(options, incumbent, other, plane, mask, rgb, sky, method, appearance, np, project):
    points = np.column_stack(np.nonzero(mask)[::-1])[::max(1, int(mask.sum()) // 2048)] + .5

    def snapped(H):
        H = np.asarray(H)
        return project(H, np.floor(project(np.linalg.inv(H), points)) + .5)

    incumbents = [snapped(incumbent["H"])]
    if other is not None:
        incumbents.append(snapped(other["chart"]["H"]))

    def distinctness(candidate):
        projection = snapped(candidate["H"])
        fractions = []
        for comparison in incumbents:
            residual = np.linalg.norm(projection - comparison, axis=-1)
            valid = np.isfinite(residual)
            fractions.append(float(np.mean(valid & (residual >= DISTINCT_PIXELS))))
        return fractions

    ranked = sorted(options, key=lambda option: (-option["score"], option["name"]))
    ranks = {option["name"]: index for index, option in enumerate(ranked, start=1)}
    # Prefer options passing the real selector. Keep a rejected bank offer as a diagnostic if eligible
    # alternatives are absent and its independently fitted chart still has source-supported cells.
    sampled = 0
    for option in sorted(ranked, key=lambda candidate: not eligible(candidate)):
        try:
            fractions = distinctness(option)
            if min(fractions) < DISTINCT_FRACTION:
                continue
            sampled += 1
            chart = appearance._fit_chart(plane, incumbent, option, method, mask, rgb)
        except np.linalg.LinAlgError:
            continue
        bordered, drops = appearance.border_filter([chart], sky)
        fitted, decisions = appearance.apply_appearance(
            {"charts": []}, {chart["id"]: bordered[0]},
            {chart["id"]: dict(method=method, option=option["name"], score=option["score"])}, rgb,
        )
        if fitted["charts"] and exportable(fitted["charts"][0]):
            return dict(
                method=method, bank_rank=ranks[option["name"]], passed_selector_proof=eligible(option),
                offer=option, chart=fitted["charts"][0], sky_vetoes=drops.get(chart["id"], []),
                appearance=decisions[chart["id"]], comparison_changed_fractions=fractions,
                exportable_cells=len(exportable(fitted["charts"][0])),
            ), sampled
        if sampled >= 4:
            break
    return None, sampled


def collect(args):
    # Set numerical worker limits before importing NumPy or OpenCV.
    for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[key] = "1"
    os.environ["MCIR_PREPARED_ATLAS_26_3"] = str(args.atlas)
    check(args.atlas / "atlas.json", ATLAS_SHA256)
    head = subprocess.check_output(["git", "-C", str(args.legacy), "rev-parse", "HEAD"], text=True).strip()
    if head != LEGACY_REVISION:
        raise ValueError("Use the archived Appearance Grid revision")
    sys.dont_write_bytecode = True
    sys.path[:0] = [str(args.legacy), str(args.runtime / "opencv-4.12.0.88"),
                    str(args.runtime / "onnxruntime-1.23.2")]
    import cv2
    import numpy as np
    import training

    cv2.setNumThreads(1)
    training.__path__.append(str(args.legacy / "training"))
    from benchmark.independent_texture_grid import select_grid
    from engine import floating_appearance_grid as appearance
    from engine.floating_sky import sky_support
    from engine.geometry import project
    from runtime.mode import image_only

    replay_path = args.replay / "scores.json"
    replay = read(replay_path)
    if replay["revision"] != head or replay["atlas_sha256"] != ATLAS_SHA256:
        raise ValueError("V1 replay differs from the archived code and atlas")
    start = perf_counter()
    rows, skips = [], []
    for entry in replay["frames"]:
        if len(rows) >= args.limit or perf_counter() - start >= args.seconds:
            break
        identifier = entry["id"]
        folder = args.replay / identifier
        build = folder / "build"
        rgb_path = folder / "screenshot.png"
        handoff_path = build / "source-handoff/surfaces.json"
        packet_path = build / "charts.json"
        assembly_path = build / "assembly.json"
        oriented_path = build / "oriented-charts.json"
        decisions_path = build / "decisions.json"
        check(rgb_path, entry["rgb_sha256"])
        check(build / "reconstruction.zip", entry["pack_sha256"])
        handoff, packet, assembly, oriented, decisions = map(read, (handoff_path, packet_path, assembly_path,
                                                                    oriented_path, decisions_path))
        if packet["source_sha256"] != entry["rgb_sha256"] or packet["surfaces_sha256"] != digest(handoff_path):
            raise ValueError(f"Source handoff differs for {identifier}")
        charts = {chart["id"]: chart for chart in packet["charts"]}
        oriented_charts = {chart["id"]: chart for chart in oriented["charts"]}
        with Image.open(rgb_path) as screenshot:
            image = screenshot.convert("RGB")
            rgb = np.asarray(image)
            sky = sky_support(image)
        chosen_plane = mask = None
        for plane in appearance._largest_walls(handoff["planes"], 1000, 3):
            key = plane["id"]
            if key not in charts or key not in assembly["selected_origins"] or any(
                    cid.startswith(key + "~p") for cid in charts):
                continue
            wall = appearance.native_mask(plane, image.size) & ~sky
            if wall.sum() >= 1000:
                chosen_plane, mask = plane, wall
                break
        if chosen_plane is None:
            skips.append(dict(id=identifier, reason="No selected unsplit chart on a top-three source wall"))
            continue
        key = chosen_plane["id"]
        incumbent = charts[key]
        if key not in oriented_charts:
            raise ValueError(f"Selected wall lacks archived orientation: {identifier}/{key}")
        variants, audits = [], []
        with image_only():
            for local, method in BANKS:
                if perf_counter() - start >= args.seconds:
                    break
                stage_start = perf_counter()
                selected, options, _ = select_grid(rgb, mask, local=local)
                alternate, sampled = take_distinct(options, incumbent, variants[0] if variants else None,
                                                      chosen_plane, mask, rgb, sky, method, appearance, np, project)
                audits.append(dict(method=method, offers=len(options), proof_eligible=sum(map(eligible, options)),
                                   selected=selected["name"] if selected is not None else None,
                                   resampled_distinct_offers=sampled, seconds=perf_counter() - stage_start))
                if alternate is not None:
                    variants.append(alternate)
        rows.append(dict(
            id=identifier, family=entry["family"], chart=key, source_size=image.size,
            image_sha256=entry["rgb_sha256"], pack_sha256=entry["pack_sha256"],
            surfaces_sha256=digest(handoff_path), charts_sha256=digest(packet_path),
            assembly_sha256=digest(assembly_path), oriented_sha256=digest(oriented_path),
            decisions_sha256=digest(decisions_path), support_pixels=int(mask.sum()),
            mask_sha256=sha256(mask.tobytes()).hexdigest(),
            incumbent=dict(chart=incumbent, selected_origin=assembly["selected_origins"][key],
                           selected_axes=oriented_charts[key]["axes"],
                           selected_normal_axis=oriented_charts[key]["normal_axis"],
                           appearance_decision=decisions["appearance_grids"].get(key),
                           exportable_cells=len(exportable(incumbent))),
            banks=audits, alternatives=variants,
        ))
        print(f"{identifier} {key}: {len(variants)} distinct supported alternatives", flush=True)

    return dict(
        scope="Source-only coverage preflight. Each offer is an actual archived folded/local texture-bank output. "
              "No labels, registrations, or downstream placements were used to create the offers.",
        limitation="The pre-appearance incumbent packet was temporary in the original build. The final archived "
                   "selected chart is the incumbent here. The pre-fit improvement and cross-bank gates were not "
                   "replayed. Proof-eligible options and any rejected but source-supported alternatives are marked. "
                   "No joins, orientations or exports were rerun for candidates.",
        wall_rule="Replay the largest selected unsplit chart among the original top-three wall candidates per frame, "
                  "using only its native source mask with the production sky cut. Process archive order.",
        distinct_rule=dict(displaced_pixels=DISTINCT_PIXELS, support_fraction=DISTINCT_FRACTION,
                           method="Compare nearest projected lattice centers at sampled source-mask pixels"),
        legacy_revision=head, replay_sha256=digest(replay_path), atlas_sha256=ATLAS_SHA256,
        snapshot_sha256=replay["development_sha256"], evaluator_sha256=digest(Path(__file__)),
        requested_views=args.limit, wall_time_budget_seconds=args.seconds,
        elapsed_seconds=perf_counter() - start, frames=rows, skipped=skips,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("atlas", "legacy", "runtime", "replay", "out"):
        parser.add_argument("--" + name, type=lambda value: Path(value).resolve(), required=True)
    parser.add_argument("--limit", type=int, choices=range(1, 7), default=6)
    parser.add_argument("--seconds", type=int, default=225)
    args = parser.parse_args()
    if args.out.exists() or not 1 <= args.seconds <= 235:
        parser.error("Use a fresh output file and a 1–235 second budget")
    result = collect(args)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False, default=json_value)
        stream.write("\n")


if __name__ == "__main__":
    main()
