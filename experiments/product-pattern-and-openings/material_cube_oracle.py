"""Diagnostic replay with the oracle assumption that every photographed block is a full cube."""

import argparse
from pathlib import Path
import sys

import numpy as np

import material_all_visible_faces as replay
from material_face_bank import FaceBank
from material_shape_inventory import producer_panel
from material_track import check, read, write
from training.dataset import digest


ARM = "oracle_exclude_known_partial"


def configure(inventory):
    partial = set(inventory["by_model_shape"]["mapped/nonfull"])

    class OracleFaceBank(FaceBank):
        def __init__(self, atlas, client, device):
            super().__init__(atlas, client, device)
            if len(self.names) != inventory["mapped_atlas_ids"] or not partial <= self.lookup.keys():
                raise ValueError("The shape inventory does not match the open atlas")
            self.eligible = np.array([name not in partial for name in self.names])

        def ranks(self, faces, values):
            choices, proposed = super().ranks(faces, values)
            flat = self.face_costs(np.asarray([row[2] for row in values])).mean(0)
            choices[ARM] = self.names[np.where(self.eligible, flat, np.inf).argmin()]
            return choices, proposed

        def facts(self):
            return {**super().facts(), ARM: int(self.eligible.sum())}

    # Configure the isolated CLI process to reuse the frozen source and score stages.
    replay.FaceBank = OracleFaceBank
    replay.NEW_ARMS = (*replay.NEW_ARMS, ARM)
    replay.ARMS = (*replay.ARMS, ARM)
    replay.PAIRS = (*replay.PAIRS, ("open_all", ARM))


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--inventory", type=Path, required=True)
    args, remaining = parser.parse_known_args()
    pointers = argparse.ArgumentParser(add_help=False)
    pointers.add_argument("command", choices=("source", "grade"))
    pointers.add_argument("--run", type=Path, required=True)
    pointers.add_argument("--out", type=Path, required=True)
    scope, _ = pointers.parse_known_args(remaining)
    script_hash = digest(Path(__file__))
    inventory_hash = digest(args.inventory)
    inventory = read(args.inventory)
    frozen = read(scope.run / "source-receipt.json")
    if inventory["atlas_sha256"] != frozen["atlas"]:
        raise ValueError("Shape inventory and source atlas identities differ")
    receipt_path = scope.out / "source-receipt.json"
    if scope.command == "grade":
        receipt = read(receipt_path)
        if receipt["cube_oracle"] != dict(script_sha256=script_hash, inventory_sha256=inventory_hash,
                                          configured_from_reference=True, no_crop="unchanged open RGB fallback"):
            raise ValueError("Cube oracle prediction receipt changed")
        panel = Path(frozen["paths"]["panel"])
        check(panel, frozen["panel_sha256"])
        counts = producer_panel(Path(frozen["paths"]["root"]), panel)["visible_by_geometry"]
        if set(counts) != {"full_cube"}:
            raise ValueError("The cube oracle is only valid on the all-full reference panel")
    configure(inventory)
    sys.argv[1:] = remaining
    replay.main()
    if scope.command == "source":
        receipt = read(receipt_path)
        receipt["cube_oracle"] = dict(script_sha256=script_hash, inventory_sha256=inventory_hash,
                                     configured_from_reference=True, no_crop="unchanged open RGB fallback")
        write(receipt_path, receipt)


if __name__ == "__main__":
    main()
