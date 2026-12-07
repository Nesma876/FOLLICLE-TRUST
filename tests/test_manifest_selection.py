import csv
import io
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import zipfile

import pandas as pd

from follicle_trust.datasets.manifest import inventory
from follicle_trust.selection import select_one_per_participant


class ManifestSelectionTest(unittest.TestCase):
    def test_inventory_uses_only_metadata_and_member_names(self):
        rows = [
            ("synthetic-A", "2020-02", "1.3.1", "1", "Poor"),
            ("synthetic-A", "2020-01", "1.3.2", "1", ""),
            ("synthetic-B", "2020-01", "1.3.3", "2", "Good"),
        ]
        source = io.StringIO()
        writer = csv.writer(source)
        writer.writerow(["PatientID", "Date", "SOPInstanceUID", "cycle_name", "ImageQuality",
                         "spacing", "Location", "fold", "CompleteStructure", "BestSeriesOrganInstance"])
        for row in rows:
            writer.writerow([*row, "0.5,0.2,0.3", "left", "0", "", ""])
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "fixture.zip"
            with zipfile.ZipFile(path, "w") as archive:
                archive.writestr("Data/image_metadata.csv", source.getvalue())
                for uid in ("1.3.1", "1.3.2"):
                    for directory in ("raw_ultrasound_images", "validated_segmentations"):
                        archive.writestr(f"Data/BiCycleStudy/{directory}/{uid}.dcm", b"fixture")
            quality, mapping = inventory(path, b"example key" * 3)
            self.assertEqual((quality, mapping), inventory(path, b"example key" * 3))
            self.assertNotEqual(quality, inventory(path, b"another key" * 3)[0])
            work = Path(folder)
            out = work / "manifests"
            subprocess.run([sys.executable, "-m", "follicle_trust.datasets.manifest",
                            str(path), str(out), "--key-file", str(work / "key"), "--init-key"],
                           check=True, capture_output=True)
            selected = work / "selected.csv"
            subprocess.run([sys.executable, "-m", "follicle_trust.selection",
                            str(out / "folliclefinder_metadata.csv"), str(out / "uid_manifest.csv"),
                            str(selected)], check=True, capture_output=True)
            self.assertEqual(len(pd.read_csv(selected)), 2)
        by_id = {row["acquisition_id"]: row for row in quality}
        first, second, third = (by_id[row["acquisition_id"]] for row in mapping)
        self.assertEqual(first["participant_id"], second["participant_id"])
        self.assertEqual(first["cycle_id"], second["cycle_id"])
        self.assertTrue(first["visit_id"].endswith("-02"))
        self.assertTrue(second["visit_id"].endswith("-01"))
        self.assertEqual(second["image_quality"], "Missing")
        self.assertEqual(third["status"], "missing_member")
        self.assertEqual(first["spacing_z_mm"], 0.5)

    def test_selector_uses_historical_sort_tie_break_and_fallback(self):
        metadata = pd.DataFrame([
            ("A", "A2", "Poor", 1.0), ("A", "A1", "Poor", 1.0), ("A", "A3", "Good", 0.1),
            ("B", "B1", "Poor", 2.0), ("B", "B2", "Good", 1.0), ("B", "B3", "Good", 1.5),
            ("C", "C1", "Good", 0.5), ("C", "C2", "Poor", 0.6),
            ("D", "D1", "Bad", 1.0), ("D", "D2", "Bad", 2.0),
        ], columns=["participant_id", "acquisition_id", "image_quality", "spacing_z_mm"])
        metadata["spacing_y_mm"] = metadata["spacing_z_mm"]
        metadata["spacing_x_mm"] = metadata["spacing_z_mm"]
        mapping = metadata[["participant_id", "acquisition_id"]]
        selected = select_one_per_participant(metadata.iloc[::-1], mapping)
        self.assertEqual(selected.acquisition_id.tolist(), ["A1", "B3", "C1", "D2"])
