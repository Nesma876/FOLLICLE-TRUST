"""Run authorized USOVA3D native topology in memory from the official ZIP."""
import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import subprocess
import zipfile

import numpy as np
from .instance_fidelity import compare, describe, native

# Fingerprint of the sorted training catalogue volume numbers.
TRAINING_ROSTER_SHA256 = "955c57a25ff57d2bf6a55c7c090d153c16f58609515e82b6880e8281c054356f"


def training_members(archive):
    """Validate the official training catalogue from ZIP member names only."""
    vtk_names = [name for name in archive.namelist() if name.endswith(".vtk")]
    members = {PurePosixPath(name).name: name for name in vtk_names}
    acquisitions = sorted(
        int(match[1]) for name in members if (match := re.fullmatch(r"vol([0-9]+)\.vtk", name))
    )
    roster = ",".join(map(str, acquisitions)).encode("ascii")
    expected = {f"vol{i}{suffix}.vtk" for i in acquisitions
                for suffix in ("", "_f_r1", "_f_r2", "_o_r1", "_o_r2")}
    if (hashlib.sha256(roster).hexdigest() != TRAINING_ROSTER_SHA256
            or set(members) != expected or len(members) != len(vtk_names)):
        raise ValueError("Archive differs from official Training Set 2019")
    return members, acquisitions


def read_labels(archive, member):
    with archive.open(member) as stream:
        header = [stream.readline().split() for _ in range(10)]
        if (header[2] != [b"BINARY"] or header[3] != [b"DATASET", b"STRUCTURED_POINTS"]
                or header[4][:1] != [b"DIMENSIONS"] or header[8][2:] != [b"unsigned_char"]
                or header[9] != [b"LOOKUP_TABLE", b"default"]):
            raise ValueError("Unexpected official label format")
        shape = tuple(map(int, header[4][1:]))[::-1]
        size = int(np.prod(shape))
        if len(shape) != 3 or min(shape) < 1 or header[7] != [b"POINT_DATA", str(size).encode()]:
            raise ValueError("Invalid VTK dimensions")
        payload = stream.read()
        if len(payload) < size or payload[size:].strip():
            raise ValueError("Invalid scalar payload")
        return np.frombuffer(payload, dtype=np.uint8, count=size).reshape(shape)


def aggregate(records, pairs):
    result = {"acquisitions": len(pairs), "readers": {}}
    for rater in ("r1", "r2"):
        rows = [r[rater] for r in records]
        result["readers"][rater] = {
            "affected": sum(r["contrasts"][0] > 0 for r in rows),
            "affected_summary": describe([r["contrasts"][0] > 0 for r in rows]),
            "gap": describe([r["contrasts"][0] for r in rows]),
            "relative": describe([r["relative"] for r in rows]),
            "annotation_count": len(rows),
            "original_labels": sum(r["original_positive_labels"] for r in rows),
            "contiguous": sum(r["audit"]["contiguous"] for r in rows),
            "boundary_labels": sum(r["audit"]["labels_at_boundary"] for r in rows),
            "disconnected_labels": [sum(r["audit"]["disconnected"][i] for r in rows) for i in range(3)],
            "contact_pairs": [sum(len(r["audit"]["contacts"][i]) for r in rows) for i in (1, 2, 3)],
            "reconstruction": {c: {k: sum(r["by_connectivity"][c][k] for r in rows)
                                   for k in ("mergers", "fragments", "complex_groups", "exact_supports")}
                               for c in (6, 18, 26)},
        }
    result["paired"] = {k: describe([p[k] for p in pairs if p[k] is not None])
                        for k in ("mean_c", "mean_r", "difference", "absolute_difference", "ratio",
                                  "original_label_gap", "interaction", "absolute_interaction")}
    result["paired"].update({k: sum(p[k] for p in pairs) for k in
                             ("zero_denominator", "gap_magnitude_changes", "direction_reversal")})
    result["paired"].update({k: sum(p["comparison"] == k for p in pairs) for k in ("greater", "equal", "lower")})
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path, help="Local output directory outside the repository")
    parser.add_argument("--authorized", action="store_true")
    args = parser.parse_args()
    if not args.authorized or args.output.resolve().is_relative_to(Path.cwd()):
        parser.error("Authorization and an output path outside the repository are required")
    if args.output.exists():
        parser.error("Choose a new output directory")
    with args.archive.open("rb") as file:
        archive_hash = hashlib.file_digest(file, "sha256").hexdigest()
    records, pairs = [], []
    with zipfile.ZipFile(args.archive) as archive:
        members, acquisitions = training_members(archive)
        for index, acquisition in enumerate(acquisitions, 1):
            row = {}
            shapes = set()
            for rater in ("r1", "r2"):
                labels = read_labels(archive, members[f"vol{acquisition}_f_{rater}.vtk"])
                shapes.add(labels.shape)
                row[rater] = native(labels)
                if not row[rater]["original_positive_labels"] or not row[rater]["audit"]["contiguous"]:
                    raise ValueError("Unexpected official follicle label encoding")
                row[rater]["audit"]["contacts"] = {
                    k: [[*pair, total] for pair, total in pairs_dict.items()]
                    for k, pairs_dict in row[rater]["audit"]["contacts"].items()
                }
            if len(shapes) != 1:
                raise ValueError("Paired array dimensions differ")
            records.append(dict(acquisition=acquisition, **row))
            pairs.append(compare(row["r1"], row["r2"]))
            print(f"Completed {index}/{len(acquisitions)}", flush=True)
    stats = aggregate(records, pairs)
    stats["run"] = dict(archive_sha256=archive_hash, numpy=np.__version__,
                        git_commit=subprocess.run(["git", "rev-parse", "HEAD"], cwd=Path.cwd(), text=True, capture_output=True).stdout.strip() or None,
                        sources={name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
                                 for name in ("usova_native.py", "instance_fidelity.py", "benchmark.py")})
    args.output.mkdir(parents=True, exist_ok=False)
    for name, value in (("private_detail", {"records": records, "pairs": pairs}), ("summary", stats)):
        (args.output / f"{name}.json").write_text(json.dumps(value, indent=2, default=lambda v: v.item()), encoding="utf-8")


if __name__ == "__main__":
    main()
