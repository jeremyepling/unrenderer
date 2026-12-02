"""Check discrete upright heading on verified geometry outputs. This script performs no inference."""

import argparse
from collections import Counter
import json
from pathlib import Path
import sys
from time import perf_counter


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "realistic-v2-pilot"))
from evaluate import ARMS as RGB_NAMES, TIERS, cohort, registration, summarize
from hybrid_grade import verified
from evaluation.training_report import trace
from training.dataset import digest, frame


ROTATIONS = (0, 90, -90, 180)
GEOMETRY_ARMS = (
    "source", "recorded-camera", "first-hit-depth", "recorded-camera-and-first-hit-depth",
    "owner-center-depth", "recorded-camera-and-owner-center-depth",
    "recorded-camera-and-owner-center",
)
RGB_ARMS = dict(zip(("old-rgb", "v2-native"), RGB_NAMES, strict=True))
ARMS = (*GEOMETRY_ARMS, *RGB_ARMS)
NAMES = {
    "source": "Historical source", "recorded-camera": "Recorded camera",
    "first-hit-depth": "First-hit depth", "recorded-camera-and-first-hit-depth": "Camera + first-hit depth",
    "owner-center-depth": "Owner-center depth", "recorded-camera-and-owner-center-depth": "Camera + owner-center depth",
    "recorded-camera-and-owner-center": "Camera + exact owner center",
    **RGB_ARMS,
}
METRICS = ("visible", "output", "correct", "correct_id", "own", "own_id", "extras", "missing")
POLICY = (
    "Choose the proper upright rotation and integer translation with maximal parent-coordinate overlap. "
    "Tie order is 0, +90, -90, 180 degrees, followed by the original lexicographic translation tie rule. "
    "Use that alignment for the unchanged filtered roster, IDs and pixel witnesses."
)


def read(path):
    return json.loads(path.read_bytes())


def rotate(build, angle):
    def point(x, y, z):
        return {0: (x, y, z), 90: (z, y, -x), -90: (-z, y, x), 180: (-x, y, -z)}[angle]
    return dict(build, blocks=[dict(row, xyz=point(*row["xyz"])) for row in build["blocks"]])


def shifted(point, offset):
    return tuple(v+d for v, d in zip(point, offset, strict=True))


def assess(parent, filtered, owners, visible, truth, angle):
    parent_coords = {row["xyz"] for row in rotate(parent, angle)["blocks"]}
    shift = registration(parent_coords, truth)
    parent_correct = sum(shifted(point, shift) in truth for point in parent_coords)
    traced = trace(rotate(filtered, angle), owners, visible, shift)
    hits = truth.keys() & traced.keys()
    exact = {p for p in hits if traced[p][1] == truth[p]}
    own = {p for p in hits if traced[p][0]}
    score = dict(visible=len(truth), output=len(traced), correct=len(hits), correct_id=len(exact),
                 own=len(own), own_id=len(own & exact), extras=len(traced)-len(hits),
                 missing=len(truth)-len(hits))
    return dict(rotation=angle, shift=shift, parent_correct=parent_correct, **score)


def compare(root, entry, args, geometry, rgb):
    _, owners, visible = frame(root, entry, "validation")
    truth = {tuple(b["xyz_world"]): b["block_id"] for b in visible.values()}
    out = dict(id=entry["id"], family=entry["family"], tier=entry["tier"], arms={})
    for arm in ARMS:
        if arm in RGB_ARMS:
            original = rgb["arms"][RGB_ARMS[arm]]
            proof = dict(output=original["build_sha256"])
            parent = filtered = verified(args.rgb / original["build_file"], proof["output"])
        else:
            path = args.geometry / "builds" / arm
            original = geometry["arms"][arm]
            proof = geometry["builds"][arm]
            parent = verified(path / f"{entry['id']}-parent.json", proof["parent"])
            filtered = verified(path / f"{entry['id']}-filtered.json", proof["filtered"])
        candidates = [assess(parent, filtered, owners, visible, truth, angle) for angle in ROTATIONS]
        if (tuple(original["registration"]) != candidates[0]["shift"]
                or original.get("correct") != candidates[0]["correct"]
                or any(original[k] != candidates[0][k] for k in METRICS)):
            raise ValueError(f"Translation-only parity failed: {entry['id']} / {arm}")
        selected = max(candidates, key=lambda row: row["parent_correct"])
        out["arms"][arm] = dict(candidates=candidates, chosen=selected, build_sha256=proof)
    return out


def aggregate(rows):
    def collapse(data):
        return dict(summarize(data), rotation_counts=Counter(str(row["rotation"]) for row in data),
                    **{key: sum(row[key] for row in data) for key in ("visible", "output", "parent_correct")})
    return {
        arm: dict(translation=collapse([row["arms"][arm]["candidates"][0] for row in rows]),
                  yaw=collapse([row["arms"][arm]["chosen"] for row in rows]))
        for arm in ARMS
    }


def render(receipt):
    yield "# Upright heading sensitivity across V2 validation"
    yield ""
    yield ("An image leaves global Minecraft compass heading ambiguous. The scorer applies the same four upright "
           "rotations to each arm and selects by coordinate overlap. The archived builds, learned material IDs "
           "and winning image samples remain fixed. Each direct RGB output supplies its own alignment with no "
           "adjacency filtering. Hybrid arms use the 57-ID historical head, while V2 native uses its 126-ID vocabulary. "
           "Directional block states are outside this comparison. "
           "An exporter using this transformation would rotate directional states consistently with the build.")
    yield ""
    yield POLICY
    yield ""
    for title, arms in receipt["summary"].items():
        yield f"## {title}"
        yield ""
        yield ("| Geometry | Alignment | Visible | Correct positions | Position + ID | Photographed positions | "
               "Photographed position + ID | Extras | Chosen turns (0°, +90°, −90°, 180°) |")
        yield "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |"
        for arm in ARMS:
            for policy, alignment in (("translation", "Translation"), ("yaw", "Upright turns + translation")):
                counts = arms[arm][policy]
                stats = " | ".join(f"{counts[k]:,}" for k in ("visible", "correct", "correct_id", "own", "own_id", "extras"))
                turns = ", ".join(str(counts["rotation_counts"].get(str(angle), 0)) for angle in ROTATIONS)
                yield f"| {NAMES[arm]} | {alignment} | {stats} | {turns} |"
        yield ""
    yield "The original geometry report preserves its translation-only numbers. This reference-assisted check measures sensitivity to upright heading under the same rule for each arm."
    yield ""
    yield "[Compact results and input fingerprints](yaw-full-summary.json)"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "validation", "geometry", "rgb", "out"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    args = parser.parse_args()
    mark = perf_counter()
    geometry_scores = args.geometry / "scores.json"
    rgb_scores = args.rgb / "scores.json"
    prior = read(geometry_scores)
    prior_rgb = read(rgb_scores)["validation"]
    entries = cohort(args.root, args.validation, "validation")
    if (len(entries) != 108 or prior["scope"] != "all"
            or prior["manifest_sha256"] != digest(args.validation)
            or prior_rgb["snapshot_sha256"] != prior["manifest_sha256"]):
        raise ValueError("Expected the complete frozen V2 geometry result")
    observed = {row["id"]: row for row in prior["frames"]}
    observed_rgb = {row["id"]: row for row in prior_rgb["frames"]}
    if set(observed) != {row["id"] for row in entries} or set(observed_rgb) != set(observed):
        raise ValueError("Missing saved build rows")
    args.out.mkdir(parents=True, exist_ok=False)
    rows = []
    for entry in entries:
        rows.append(compare(args.root, entry, args, observed[entry["id"]], observed_rgb[entry["id"]]))
        if len(rows) % 18 == 0:
            print(f"{len(rows)}/{len(entries)} images", flush=True)
    scopes = {"All tiers": rows, **{title: [row for row in rows if row["tier"] == tier]
                                 for tier, title in TIERS.items()}}
    receipt = dict(validation_sha256=digest(args.validation), prior_geometry_scores_sha256=digest(geometry_scores),
                   prior_rgb_scores_sha256=digest(rgb_scores),
                   scorer_sha256=digest(Path(__file__)), device="cpu", policy=POLICY, rotations=ROTATIONS,
                   families=len({row["family"] for row in rows}), images=len(rows),
                   build_files_verified=(2*len(GEOMETRY_ARMS)+len(RGB_ARMS))*len(rows),
                   summary={title: aggregate(group) for title, group in scopes.items()}, seconds=perf_counter()-mark)
    (args.out / "scores.json").write_text(json.dumps(dict(receipt, frames=rows), indent=2) + "\n", encoding="utf-8")
    (args.out / "yaw-full-summary.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    (args.out / "YAW_FULL.md").write_text("\n".join(render(receipt)) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
