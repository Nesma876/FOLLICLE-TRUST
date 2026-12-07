import hashlib
import tempfile
import unittest
from unittest.mock import patch
from zipfile import ZipFile
from pathlib import Path

import numpy as np

from follicle_trust.annotation_variability import paired
from follicle_trust.benchmark import label
from follicle_trust.contact_graph import exact_partition
from follicle_trust.datasets.vtk import vtk_scalar
from follicle_trust.instance_fidelity import native
from follicle_trust.morphometry import equivalent_diameter_mm, extract_morphometry
from follicle_trust.resampling import rt
from follicle_trust.usova_native import training_members


class EndpointTest(unittest.TestCase):
    def test_synthetic_equal_count_cancellation(self):
        reference = np.array([1, 2, 0, 3, 0, 3]).reshape(1, 1, -1)
        result = native(reference)
        self.assertEqual(result["counts"], (3, 3, 3))
        self.assertFalse(exact_partition(reference, label(reference > 0, 6)))
        for row in result["by_connectivity"].values():
            self.assertEqual(row["mergers"], 1)
            self.assertEqual(row["fragments"], 1)

    def test_paired_three_readers(self):
        maps = [native(np.array(x).reshape(1, 1, -1)) for x in
                ([1, 0, 0, 0, 0], [1, 0, 2, 0, 0], [1, 0, 2, 0, 3])]
        result = paired(maps)
        self.assertEqual(result["mean_c"], 0)
        self.assertAlmostEqual(result["mean_r"], 4 / 3)
        self.assertIsNone(paired([maps[0]] * 3)["ratio"])

    def test_empty_foreground(self):
        result = native(np.zeros((2, 2, 2), dtype=int))
        self.assertEqual(result["counts"], (0, 0, 0))
        self.assertEqual(result["foreground"], 0)

    def test_physical_volume_and_diameter(self):
        labels = np.ones((1, 2, 3), dtype=int)
        row = extract_morphometry(labels, (2, 3, 4))[0]
        self.assertEqual(row["volume_mm3"], 144)
        self.assertAlmostEqual(equivalent_diameter_mm(144), (864 / np.pi) ** (1 / 3))

    def test_roundtrip_preserves_constant_grid(self):
        source = np.ones((4, 4, 4), dtype=float)
        for order in (0, 1):
            np.testing.assert_array_equal(rt(source, 2, order), source)

    def test_vtk_unsigned_scalar_payload(self):
        header = (b"# vtk DataFile Version 3.0\nsynthetic\nBINARY\n"
                  b"DATASET STRUCTURED_POINTS\nDIMENSIONS 2 2 1\n"
                  b"ORIGIN 0 0 0\nSPACING 1 1 1\nPOINT_DATA 4\n"
                  b"SCALARS volume unsigned_char 1\nLOOKUP_TABLE default\n")
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "fixture.vtk"
            path.write_bytes(header + bytes([0, 7, 0, 4]))
            np.testing.assert_array_equal(vtk_scalar(path)[0].data, [[[0, 7], [0, 4]]])
            path.write_bytes(header + bytes([0, 7, 0]))
            with self.assertRaises(ValueError):
                vtk_scalar(path)

    def test_training_catalogue_discovers_members_without_reading_payloads(self):
        names = [f"fixture/vol{number}{suffix}.vtk" for number in (907, 903)
                 for suffix in ("", "_f_r1", "_f_r2", "_o_r1", "_o_r2")]
        digest = hashlib.sha256(b"903,907").hexdigest()
        with tempfile.TemporaryDirectory() as folder:
            fixture = Path(folder) / "synthetic.zip"
            with ZipFile(fixture, "w") as archive:
                for name in names:
                    archive.writestr(name, b"")
            with ZipFile(fixture) as archive, patch(
                "follicle_trust.usova_native.TRAINING_ROSTER_SHA256", digest
            ), patch.object(archive, "open", side_effect=AssertionError("Payload read")):
                members, indices = training_members(archive)
                self.assertEqual(indices, [903, 907])
                self.assertEqual(set(members.values()), set(names))
            with ZipFile(fixture) as archive:
                with self.assertRaises(ValueError):
                    training_members(archive)
