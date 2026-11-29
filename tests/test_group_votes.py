import unittest

import numpy as np

from unrenderer.group_votes import group_votes


class GroupVotesTests(unittest.TestCase):
    def test_group_selects_supported_pair(self):
        blocks = group_votes(
            np.array([[1, 1, 2]]), np.array([[0.6, 0.6, 0.9]]),
            np.array([[[0., 0., 0.], [0., 0., 0.], [2., 0., 0.]]]),
            np.ones((2, 1, 3)), ["stone", "sand"], limit_position_step=False)
        self.assertEqual(len(blocks), 1)
        self.assertEqual(blocks[0]["xyz"], [0, 0, 0])
        self.assertEqual(blocks[0]["block_id"], "stone")
        self.assertEqual(blocks[0]["evidence_xy"], [0, 0])

    def test_position_check_and_background_split_groups(self):
        blocks = group_votes(
            np.array([[1, 1, 0, 1]]), np.ones((1, 4)),
            np.array([[[0., 0., 0.], [2., 0., 0.], [3., 0., 0.], [4., 0., 0.]]]),
            np.ones((2, 1, 4)), ["stone"], limit_position_step=True)
        self.assertEqual([block["xyz"] for block in blocks],
                         [[0, 0, 0], [2, 0, 0], [4, 0, 0]])
