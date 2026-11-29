"""Build report tables from the receipts of the four-image vote round."""
import argparse
import json
from pathlib import Path


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def render_tables(folder):
    coverage = load(folder / "vote-headroom.json")["frames"]
    groups = load(folder / "grouping-diagnostic.json")["arms"]
    support = load(folder / "position-support.json")["arms"]
    tables = [
        dict(title="Available votes in the frozen reader",
             description="Uses reference owner and origin labels. This measures candidate coverage before decoding.",
             headers=["Visible blocks", "Sampled", "Any correct ID", "Any exact XYZ", "Any exact XYZ and ID"],
             rows=[[sum(row[key] for row in coverage) for key in (
                 "visible_blocks", "sampled_blocks", "any_correct_id_vote", "any_exact_xyz_vote",
                 "any_exact_xyz_and_id_vote")]]),
        dict(title="Where ownership grouping collapsed",
             description="The oracle supplies true owner links while preserving predicted foreground, XYZ and ID votes.",
             headers=["Grouping", "Components", "Largest group by photographed owners", "Coordinate collisions removed",
                      "Correct positions", "Own position + ID", "Extras"],
             rows=[[arm, sum(f["grouping"]["component_count"] for f in result["frames"]),
                    max((g["visible_owners"] for f in result["frames"]
                         for g in f["grouping"]["largest_components"]), default=0),
                    sum(f["grouping"]["proposals_dropped_by_xyz_collision"] for f in result["frames"]),
                    result["correct"], result["own_id"], result["extras"]]
                   for arm, result in groups.items()]),
        dict(title="Filtering positions with few votes",
             description="The fixed-registration column reuses the independent decoder’s translation for each image.",
             headers=["Decoder", "Position + ID F1", "Misses", "Extras", "Own + ID", "Own + ID at fixed registration"],
             rows=[[arm, f"{result['typed_f1']:.2%}", result["missing"], result["extras"], result["own_id"],
                    sum(f["fixed_registration_own_id"] for f in result["frames"])]
                   for arm, result in support.items()]),
    ]
    arms = [
        ("Regression", "pilot-regression-owner-oracle.json"),
        ("Coordinate classification", "pilot-classification-owner-oracle.json"),
        ("Regression with neighbor offsets", "pilot-relative-headroom.json"),
    ]
    if all((folder / file).exists() for _, file in arms):
        rows = []
        for name, file in arms:
            frames = load(folder / file)["frames"]
            rows.append([name, *(sum(f[key] for f in frames) for key in (
                "visible_blocks", "any_correct_id_vote", "any_exact_xyz_vote",
                "any_exact_xyz_and_id_vote", "correct_id_with_reference_owner"))])
        tables.append(dict(
            title="Held-out vote coverage with reference labels",
            description="Exact XYZ uses the reference training origin. The last column pools material scores over predicted foreground patches using the true block owner.",
            headers=["Reader", "Visible", "Any correct ID", "Any exact XYZ", "Any exact XYZ + ID", "Correct ID with true owner"],
            rows=rows))
    ray_file = folder / "ray-sensitivity.json"
    if ray_file.exists():
        sensitivity = load(ray_file)["validation"]["center_depth"]
        tables.append(dict(
            title="Camera back-projection sensitivity",
            description="Reference centres and camera. Each row changes one input and retains the same anchor. This measures tolerance to isolated perturbations.",
            headers=["Reference-assisted input", "Exact relative block positions", "Sampled block owners"],
            rows=[[label, sensitivity[key]["exact_relative_owners"], sensitivity[key]["sampled_owners"]]
                  for key, label in (("0", "Exact"), ("0.5", "Half-block depth bins"),
                                     ("1", "One-block depth bins"), ("yaw-degrees:2", "Yaw off by 2 degrees"),
                                     ("yaw-degrees:5", "Yaw off by 5 degrees"),
                                     ("pixel-step:16", "Projected centres snapped to 16-pixel grid"))]))
    return tables


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    folder = parser.parse_args().folder
    (folder / "tables.json").write_text(json.dumps(render_tables(folder), indent=2) + "\n", encoding="utf-8")
