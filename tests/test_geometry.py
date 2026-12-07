import itertools
import unittest

import numpy as np
from scipy import ndimage as ndi

from follicle_trust.contact_graph import exact_partition, measure, voxel_graph_counts


def label(mask, c):
    return ndi.label(mask, ndi.generate_binary_structure(3, (6, 18, 26).index(c) + 1))[0]


class GeometryTest(unittest.TestCase):
    def test_all_binary_two_cube_patterns(self):
        for bits in itertools.product((0, 1), repeat=8):
            mask = np.array(bits, dtype=bool).reshape(2, 2, 2)
            result = measure(mask, label, independent=True)
            self.assertEqual(voxel_graph_counts(mask), result["counts"])

    def test_nearest_distance_beyond_one_voxel(self):
        mask = np.zeros((5, 6, 7), bool)
        mask[0, 0, 0] = mask[2, 3, 0] = True
        result = measure(mask, label, independent=True)
        self.assertAlmostEqual(result["nearest_voxel"], np.sqrt(13))
        self.assertEqual(result["boundary_components"], 2)

    def test_stable_incorrect_reference(self):
        examples = ([1, 2, 0, 0, 0, 0], [1, 0, 0, 1, 0, 0], [1, 2, 0, 0, 1, 0])
        for values in examples:
            reference = np.array(values).reshape(1, 1, -1)
            result = measure(reference > 0, label, reference, independent=True)
            self.assertEqual(len(set(result["counts"])), 1)
            self.assertEqual(result["exact"], [False] * 3)
        reference = np.array([3, 0, 0, 4]).reshape(1, 1, -1)
        self.assertTrue(exact_partition(reference, np.array([2, 0, 0, 1]).reshape(1, 1, -1)))
