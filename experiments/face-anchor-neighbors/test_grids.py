import unittest

import numpy as np

from extent_bank import ORIGINAL, bank, propose_site
from mixed import unit_footprint
from proposals import UNIT, anchor_grids, homography, project, propose, translate
from source import exclusion_mask, witness_folds


class GridChecks(unittest.TestCase):
    def test_exact_face_recovers_projected_lattice(self):
        original = np.array([[44., 3., 200.], [2., 39., 140.], [.01, -.02, 1.]])
        predicted = anchor_grids(project(original, UNIT))["exact_unit_quad"]
        for offset in [(-3, 0), (0, 2), (2, -3)]:
            np.testing.assert_allclose(project(predicted, UNIT + offset), project(original, UNIT + offset))

    def test_extrapolation_never_crosses_projective_pole(self):
        grid = np.array([[100., 0., 400.], [0., 100., 200.], [-1., 0., 1.5]])
        source = np.zeros((900, 1600, 3), dtype=np.uint8)
        valid, crossing, past = propose(source, grid, offsets=[(-1, 0), (1, 0), (2, 0)])
        self.assertEqual(valid["status"], "valid")
        self.assertEqual(crossing["status"], "invalid_projection")
        self.assertEqual(past["status"], "invalid_projection")

    def test_partial_face_footprint_preserves_its_plane_and_unit_span(self):
        face = dict(xyz_world=[0, 0, 1], normal_world=[0, 0, 1],
                    corners_world=[[0., .5, 2.], [1., .5, 2.], [1., 1., 2.], [0., 1., 2.]])
        projection = np.array([[100., 0., 0., 0.], [0., 100., 0., 0.], [0., 0., 1., 0.]])
        quad, axes = unit_footprint(face, projection)
        np.testing.assert_allclose(quad, 50 * UNIT)
        np.testing.assert_allclose(axes, [[1, 0, 0], [0, 1, 0]])

    def test_extent_bank_includes_pivot_preserving_offcenter_expansion(self):
        matrix = 50 * np.eye(3)
        matrix[-1, -1] = 1
        matrix = translate([320, 220]) @ matrix
        cell = dict(matrix=matrix, quad=project(matrix, UNIT), evidence=[345, 245], chart="x", uv=[0, 0],
                    selection_sha256="a")
        size = np.array([1440, 900])
        variants = bank()
        self.assertEqual(len(variants), 29)
        options = propose_site(cell, size, size, variants)["options"]
        np.testing.assert_allclose(options[ORIGINAL]["quad"], project(matrix, UNIT))
        anchored = options["corner_2_4x"]["quad"]
        np.testing.assert_allclose(anchored[2], cell["quad"][2])
        self.assertAlmostEqual(anchored[2][1] - anchored[0][1], 200.)

    def test_witnesses_exclude_every_offered_footprint(self):
        first = (UNIT + [0, 0]).tolist()
        second = (UNIT + [2, 4]).tolist()
        xy = np.array([[[.5, .5], [2.5, 4.5], [1.5, 5.5]]])
        np.testing.assert_array_equal(exclusion_mask(xy, [first, second]), [[True, True, False]])

    def test_checkerboards_require_both_axes_for_each_fold(self):
        rows = {(0, 0): np.array([1., 0.]), (2, 0): np.array([1., 0.]), (4, 0): np.array([1., 0.]),
                (0, 1): np.array([1., 0.]), (0, 3): np.array([1., 0.]), (0, 5): np.array([1., 0.])}
        even, odd = witness_folds(rows)
        self.assertEqual(even["axes"], [1., None])
        self.assertEqual(odd["axes"], [None, 1.])


if __name__ == "__main__":
    unittest.main()
