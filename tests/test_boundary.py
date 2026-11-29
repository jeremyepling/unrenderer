import unittest
from pathlib import Path

from evaluation.score import score
from training.dataset import frame


class BoundaryTests(unittest.TestCase):
    def test_sealed_split_rejected_before_read(self):
        with self.assertRaises(ValueError):
            frame(Path("unused"), {"id": "example"}, "test")

    def test_position_registration_does_not_search_for_better_material(self):
        visible = {1: {"xyz_world": [10, 0, 0], "block_id": "a"},
                   2: {"xyz_world": [12, 0, 0], "block_id": "b"}}
        result = score({"blocks": [{"xyz": [0, 0, 0], "block_id": "b"}]}, visible)
        self.assertEqual(result["correct"], 1)
        self.assertEqual(result["missing"], 1)
        self.assertEqual(result["correct_id"], 0)

    def test_full_relative_arrangement(self):
        visible = {1: {"xyz_world": [10, 4, 2], "block_id": "a"},
                   2: {"xyz_world": [10, 4, 3], "block_id": "b"}}
        blocks = [{"xyz": [0, 0, z], "block_id": name} for z, name in enumerate("ab")]
        self.assertEqual(score({"blocks": blocks}, visible)["position_id_f1"], 1)
