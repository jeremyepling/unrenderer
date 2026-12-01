"""Synthetic checks for exposed support, unresolved crops and ID eligibility."""

import unittest

import numpy as np

from shape_cue import GRID, PARTIAL_MASKS, classify, face_samples, face_strength, rank


class ShapeCueTest(unittest.TestCase):
    def test_partial_needs_positive_background_evidence(self):
        lower_half = PARTIAL_MASKS[3]
        nowhere = np.zeros((GRID, GRID), dtype=bool)
        measured = face_strength(lower_half, ~lower_half)
        occluded = face_strength(lower_half, nowhere)
        self.assertEqual(classify([measured])[:2], ("partial", 1.))
        self.assertEqual(classify([occluded])[:2], ("unknown", 0.))

    def test_single_square_is_ambiguous(self):
        filled = np.ones((GRID, GRID), dtype=bool)
        measured = face_strength(filled, ~filled)
        self.assertEqual(classify([measured])[:2], ("unknown", 0.))
        self.assertEqual(classify([measured, measured])[:2], ("full", 1.))
        self.assertEqual(classify([measured, measured, (0., 1.)])[:2], ("conflict", 0.))

    def test_projected_front_face_has_expected_scale_and_center(self):
        intrinsic = np.array([[600., 0., 720.], [0., 600., 450.], [0., 0., 1.]])
        world = np.array([[0., 0., 10.]])
        xy, usable = face_samples(world, np.eye(3), intrinsic, 2)
        self.assertTrue(usable[0])
        np.testing.assert_allclose(xy.mean(axis=1), [[720., 450.]])
        np.testing.assert_allclose(np.ptp(xy, axis=1), 600 / 9.5 * (GRID - 1) / GRID)
        self.assertFalse(face_samples(world, np.eye(3), intrinsic, 0)[1][0])

    def test_rank_keeps_mixed_and_unknown_ids_and_uses_soft_strength(self):
        costs = np.array([0., 0., 0., 0., *([1.] * 8)])
        geometry = np.array(["full", "mixed", "unknown", "partial", *("full",) * 8])
        selected, excluded, tied = rank(costs, geometry, "partial", 1.)
        self.assertEqual(selected, [0, 1, 1])
        self.assertEqual(excluded, "full")
        self.assertEqual(tied, [[0, 1, 2, 3], [1, 2, 3], [1, 2, 3]])
        self.assertEqual(rank(costs, geometry, "partial", .7)[0], [0, 0, 1])
        self.assertEqual(rank(costs, geometry, "conflict", 0.)[0], [0, 0, 0])


if __name__ == "__main__":
    unittest.main()
