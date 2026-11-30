"""Focused tests for local annotation persistence and handoff."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from evaluation.dataset_review.__main__ import ReviewDesk


class ReviewDeskTest(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        base = Path(self.tmp.name)
        self.root = base / "dataset"
        recipe = self.root / "recipe" / "visible-block-recipes-v1.json"
        recipe.parent.mkdir(parents=True)
        recipe.write_text("{}")
        (self.root / "plan.json").write_text("{}")
        self.state = base / "state"
        self.rows = [dict(id="sample", family="arch", layout="arch-0", split="train",
                          group="example", reason="", image_path=str(self.root / "rgb.png"))]

    def desk(self):
        return ReviewDesk(self.root, self.state, self.rows)

    def test_resume_and_handoff(self):
        self.desk().save(dict(id="sample", plausibility="likely", comment="Look at base"))
        partial, = map(json.loads, self.desk().export())
        self.assertFalse(partial["complete"])
        self.desk().save(dict(id="sample", plausibility="likely", depth="partial", use="product",
                              comment="Pillar setback uncertain"))
        item, = map(json.loads, self.desk().export())
        self.assertTrue(item["complete"])
        self.assertEqual(item["frame"]["id"], "sample")
        self.assertNotIn("image_path", item["frame"])
        self.assertEqual(item["review"]["comment"], "Pillar setback uncertain")
        (self.root / "recipe" / "visible-block-recipes-v1.json").write_text("changed")
        self.assertEqual(self.desk().reviews(), {})

    def test_bad_input_and_state_location(self):
        with self.assertRaises(ValueError):
            self.desk().save({"id": "../file"})
        with self.assertRaises(ValueError):
            self.desk().save({"id": "sample", "use": "sealed"})
        with self.assertRaises(ValueError):
            ReviewDesk(self.root, self.root / "annotations", self.rows)


class CatalogTest(unittest.TestCase):
    def test_plan_cannot_move_test_family_into_training(self):
        from evaluation.dataset_review.catalog import _approved_frames
        frame = dict(id="sample-00-v0-p0-left-noon", split="train", family="sample", archetype="arch")
        spec = {"families": {"arch": [{"id": "sample", "split": "test"}]}}
        with self.assertRaises(ValueError):
            _approved_frames({"batches": [[frame]], "frame_count": 1}, spec)

    def test_sparse_and_isolated_suggestions(self):
        from evaluation.dataset_review.catalog import _classify_geometry
        base = {(x, 0, 0) for x in range(10)}
        group, _, stats = _classify_geometry(base | {(4, 3, 0)})
        self.assertEqual(group, "Small elevated components")
        self.assertEqual(stats["component_sizes"], [10, 1])
        group, _, _ = _classify_geometry(base | {(0, y, 0) for y in range(20)}
                                         | {(0, 0, z) for z in range(20)})
        self.assertEqual(group, "Sparse geometry")
