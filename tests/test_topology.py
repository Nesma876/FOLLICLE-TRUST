import unittest

import numpy as np

from follicle_trust.instance_fidelity import compare, describe, native


class TopologyTest(unittest.TestCase):
    def test_face_edge_corner_and_immutability(self):
        for voxel, expected in (((1, 1, 2), (1, 1, 1)), ((1, 2, 2), (2, 1, 1)), ((2, 2, 2), (2, 2, 1))):
            labels = np.zeros((4, 4, 4), dtype=int)
            labels[1, 1, 1], labels[voxel] = 4, 7
            saved = labels.copy()
            result = native(labels)
            self.assertEqual(result["counts"], expected)
            self.assertEqual(result["foreground"], 2)
            self.assertFalse(result["audit"]["contiguous"])
            self.assertEqual(result["by_connectivity"][26]["mergers"], 1)
            np.testing.assert_array_equal(labels, saved)

    def test_complex_mapping(self):
        labels = np.zeros((4, 4, 4), dtype=int)
        labels[0, 0, :2] = [1, 2]
        labels[3, 3, 2:] = [1, 2]
        result = native(labels)
        self.assertEqual(result["audit"]["disconnected"], [2, 2, 2])
        self.assertEqual(result["audit"]["labels_at_boundary"], 2)
        self.assertEqual(result["by_connectivity"][6]["complex_groups"], 1)

    def test_pairing_and_jackknife(self):
        labels = np.zeros((3, 3, 3), dtype=int)
        labels[0, 0, 0], labels[1, 1, 1] = 1, 2
        first = native(labels)
        self.assertIsNone(compare(first, first)["ratio"])
        second = native(labels * (labels == 1))
        self.assertEqual(compare(first, second)["ratio"], .75)
        self.assertEqual(compare(first, second)["absolute_interaction"], 1)
        stats = describe([0, 1, 2])
        self.assertEqual(stats["leave_one_unit"], "volume")
        self.assertNotIn("cluster_ci95", stats)
