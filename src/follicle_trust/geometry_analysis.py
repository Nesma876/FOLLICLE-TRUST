"""Read approved source ZIPs in place. All outputs are restricted local files."""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import zipfile

from . import usova_native as run10b
from .benchmark import label
from .contact_graph import measure
import numpy as np
import pydicom


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def usova(path):
    with zipfile.ZipFile(path) as z:
        members, acquisitions = run10b.training_members(z)
        for i in acquisitions:
            pair = {}
            for r in ("r1", "r2"):
                member = members[f"vol{i}_f_{r}.vtk"]
                labels = run10b.read_labels(z, member)
                # Independent header position and x-fast VTK stride check.
                raw = z.read(member)
                delim = b"LOOKUP_TABLE default"
                header, payload = raw.split(delim, 1)
                payload = payload.partition(b"\n")[2]
                xyz = tuple(map(int, next(line for line in header.splitlines() if line.startswith(b"DIMENSIONS")).split()[1:]))
                independent = np.frombuffer(payload, dtype="u1", count=labels.size).reshape(xyz, order="F")
                if not np.array_equal(labels, independent.T):
                    raise ValueError("VTK order disagreement")
                ids = np.unique(labels[labels > 0])
                if not np.array_equal(ids, np.arange(1, len(ids) + 1)):
                    raise ValueError("Unexpected original label IDs")
                pair[r] = measure(labels > 0, label, labels, independent=True)
                pair[r]["original_labels"] = len(ids)
            yield dict(acquisition=i, **pair)


def folliclefinder(path, manifest, historical=None):
    old = None
    if historical is not None:
        with historical.open(newline="", encoding="utf-8-sig") as file:
            old = {row["acquisition_id"]: row for row in csv.DictReader(file)}
    with manifest.open(newline="", encoding="utf-8-sig") as file:
        rows = list(csv.DictReader(file))
    if len(rows) != 533 or len({r["acquisition_id"] for r in rows}) != 533:
        raise ValueError("Expected 533 unique source acquisitions")
    if old is not None and set(old) != {r["acquisition_id"] for r in rows}:
        raise ValueError("Historical manifest mismatch")
    with zipfile.ZipFile(path) as z:
        for i, row in enumerate(rows, 1):
            ds = pydicom.dcmread(io.BytesIO(z.read(row["segmentation_zip_member"])))
            shape = (int(ds.NumberOfFrames), int(ds.Rows), int(ds.Columns))
            if int(ds.BitsAllocated) != 8 or ds.file_meta.TransferSyntaxUID.is_compressed:
                raise ValueError("Unexpected DICOM encoding")
            sem = np.frombuffer(ds.PixelData, dtype="u1", count=int(np.prod(shape))).reshape(shape)
            result = measure(sem == 3, label)
            if old is not None:
                old_counts = [int(old[row["acquisition_id"]][f"count_{c}n"]) for c in (6, 18, 26)]
                if result["counts"] != old_counts:
                    raise ValueError("Historical count disagreement")
            yield dict(acquisition=row["acquisition_id"], participant=row["participant_id"], **result)
            if i % 25 == 0:
                print(f"FollicleFinder {i}/533", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cohort", choices=("usova", "folliclefinder"))
    parser.add_argument("archive", type=Path)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--reference-counts", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--authorized", action="store_true")
    args = parser.parse_args()
    if not args.authorized or args.output.resolve().is_relative_to(Path.cwd()):
        parser.error("Provide authorization and an output path outside the repository")
    if args.cohort == "folliclefinder" and args.manifest is None:
        parser.error("FollicleFinder requires --manifest")
    path = args.archive
    before = digest(path)
    rows = list(usova(path) if args.cohort == "usova" else folliclefinder(path, args.manifest, args.reference_counts))
    if digest(path) != before:
        raise RuntimeError("Archive hash changed")
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with args.output.open("x", encoding="utf-8") as f:
        json.dump(dict(sha256=before, rows=rows), f, default=lambda v: v.item())
    print(f"Verified {args.cohort}: {len(rows)} acquisitions", flush=True)


if __name__ == "__main__":
    main()
