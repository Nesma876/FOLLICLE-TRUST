"""Independent FollicleFinder verification with DICOM decoding and skimage union-find."""
import argparse
import csv
import importlib.metadata
import io
import json
from pathlib import Path
import zipfile

import numpy as np
import pydicom
from skimage.measure import label

ROOT = Path.cwd()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("result", type=Path)
    parser.add_argument("--authorized", action="store_true")
    args = parser.parse_args()
    if not args.authorized or args.result.resolve().is_relative_to(ROOT):
        parser.error("Use authorized storage outside the repository")
    primary = {r["acquisition"]: r["counts"] for r in json.loads(args.result.read_text())["rows"]}
    manifest = args.manifest
    verified = set()
    with manifest.open(newline="") as f, zipfile.ZipFile(args.archive) as archive:
        for row in csv.DictReader(f):
            key = row["acquisition_id"]
            if key not in primary:
                continue
            with archive.open(row["segmentation_zip_member"]) as member:
                pixels = pydicom.dcmread(io.BytesIO(member.read())).pixel_array
            mask = pixels == 3
            # Integer input takes skimage's union-find implementation.
            spans = [np.flatnonzero(mask.any(axis=tuple(j for j in range(3) if j != i))) for i in range(3)]
            crop = tuple(slice(x[0], x[-1] + 1) if len(x) else slice(0, 1) for x in spans)
            native = mask[crop].astype(np.uint8)
            counts = [label(native, connectivity=c, return_num=True)[1] for c in (1, 2, 3)]
            if counts != primary[key]:
                raise RuntimeError("Independent union-find count discrepancy")
            verified.add(key)
            if len(verified) % 100 == 0:
                print(f"Independent count verification {len(verified)}/{len(primary)}", flush=True)
    if verified != set(primary):
        raise RuntimeError("Verification manifest coverage mismatch")
    result = {"scikit_image": importlib.metadata.version("scikit-image"), "acquisitions": len(verified),
              "count_comparisons": 3 * len(verified), "disagreements": 0}
    args.result.with_name("independent_folliclefinder.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
