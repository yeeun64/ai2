import unittest

from test_contracts import score_matrix
from museum_relations.supplement import context_change, focal_context, rectified_gap_ratio


class SupplementContracts(unittest.TestCase):
    def test_episode_signed_decomposition(self):
        matrix = score_matrix()
        first = focal_context(matrix, [5, 6, 7, 8], 0)
        second = focal_context(matrix, [5, 7, 6, 8], 0)
        change = context_change(first, second)
        self.assertAlmostEqual(change["centered_change"],
                               change["actual_change"] - change["reference_change"])
        self.assertEqual(first["degree"], 1)
        self.assertEqual(change["neighbor_turnover"], 1)

    def test_gap_projects_outer_edges_and_excludes_overlap(self):
        left = [[0, 0], [2, 0], [2, 2], [0, 2]]
        right = [[3, 0], [5, 0], [5, 1], [3, 1]]
        self.assertAlmostEqual(rectified_gap_ratio(left, right, same_outer_plane=True,
                                                  calibration_verified=True), .5)
        self.assertIsNone(rectified_gap_ratio(right, left, same_outer_plane=True,
                                              calibration_verified=True))
        self.assertIsNone(rectified_gap_ratio(left, right, same_outer_plane=False,
                                              calibration_verified=True))
