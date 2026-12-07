"""Audit the published six-case inter-operator HDF5 supplement in place."""
from argparse import ArgumentParser
from itertools import combinations
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import zipfile

from .instance_fidelity import native

import h5py
import numpy as np


def audit(archive_path):
    cases = {}
    sidecars = 0
    with zipfile.ZipFile(archive_path) as archive:
        for member in sorted(archive.namelist()):
            if "/3D_manual_segmentation_variation/" not in member or not member.endswith(".h5"):
                continue
            with archive.open(member) as stream:
                magic = stream.read(8)
            if magic == bytes.fromhex("0005160700020000"):
                sidecars += 1
                continue
            if magic != bytes.fromhex("894844460d0a1a0a"):
                raise ValueError("Unexpected HDF5 signature")
            path = PurePosixPath(member)
            case = path.stem.casefold()
            reader = path.parent.name.split("_")[0]
            record = cases.setdefault(case, {})
            if reader in record:
                raise ValueError("Duplicate expert annotation")
            with h5py.File(io.BytesIO(archive.read(member)), "r") as f:
                keys = {k.casefold(): k for k in f}
                image = f[keys[case]][...]
                labels = f[keys["follicle"]][...]
            if image.ndim != 3 or image.shape != labels.shape or not np.any(labels > 0):
                raise ValueError("Invalid image and label geometry")
            labels.setflags(write=False)
            point = native(labels)
            point["audit"]["contacts"] = {kind: [[*pair, total] for pair, total in pairs.items()]
                                          for kind, pairs in point["audit"]["contacts"].items()}
            point["image_identity"] = [image.shape, image.dtype.str, hashlib.sha256(image).hexdigest()]
            point["stable"] = len(set(point["counts"])) == 1
            point["count_cancellation"] = [
                c == point["original_positive_labels"] and
                point["by_connectivity"][k]["exact_supports"] != point["original_positive_labels"]
                for k, c in zip((6, 18, 26), point["counts"], strict=True)]
            record[reader] = point
    if len(cases) != 6 or sidecars != 6:
        raise ValueError("Incomplete or unexpected archive")
    for record in cases.values():
        if set(record) != {"gi", "lf", "sf"} or len({str(v["image_identity"]) for v in record.values()}) != 1:
            raise ValueError("Unpaired acquisition")
    return cases


def paired(rows):
    counts = np.asarray([r["counts"] for r in rows], dtype=int)
    ranges = np.ptp(counts, axis=1)
    pairs = [(counts[i] - counts[j]).tolist() for i, j in combinations(range(3), 2)]
    pc = float(ranges.mean())
    pr = float(np.abs(pairs).mean())
    return dict(ranges=ranges.tolist(), expert_range=np.ptp(counts, axis=0).tolist(),
                signed_pair_gaps=pairs, absolute_pair_gaps=np.abs(pairs).tolist(),
                interactions=[g[0]-g[-1] for g in pairs], mean_c=pc, mean_r=pr,
                comparison=int(np.sign(3 * int(ranges.sum()) - int(np.abs(pairs).sum()))),
                ratio=pc / pr if pr else None)


def aggregate(cases, contrasts):
    experts = {}
    for reader in ("gi", "lf", "sf"):
        rows = [r[reader] for r in cases.values()]
        total = sum(r["original_positive_labels"] for r in rows)
        experts[reader] = dict(affected=sum(not r["stable"] for r in rows), labels=total,
                               all_exact=sum(all(q["exact_supports"] == r["original_positive_labels"]
                                                 for q in r["by_connectivity"].values()) for r in rows),
                               stable_inexact=sum(r["stable"] and any(q["exact_supports"] != r["original_positive_labels"]
                                                                       for q in r["by_connectivity"].values()) for r in rows),
                               cancellation=[sum(r["count_cancellation"][i] for r in rows) for i in range(3)],
                               contact_pairs=[sum(len(r["audit"]["contacts"][c]) for r in rows) for c in (1, 2, 3)],
                               by_connectivity={k: {m: sum(r["by_connectivity"][k][m] for r in rows)
                                                     for m in ("exact_supports", "mergers", "fragments", "complex_groups")}
                                                for k in (6, 18, 26)})
    return dict(acquisitions=len(cases), experts=experts,
                affected_acquisitions=sum(any(not r["stable"] for r in row.values()) for row in cases.values()),
                nonzero_pairwise_acquisitions=sum(r["mean_r"] > 0 for r in contrasts.values()),
                mean_c=float(np.mean([r["mean_c"] for r in contrasts.values()])),
                mean_r=float(np.mean([r["mean_r"] for r in contrasts.values()])),
                median_c=float(np.median([r["mean_c"] for r in contrasts.values()])),
                median_r=float(np.median([r["mean_r"] for r in contrasts.values()])),
                mean_expert_range=np.mean([r["expert_range"] for r in contrasts.values()], axis=0).tolist(),
                nonzero_interaction_cases=sum(any(r["interactions"]) for r in contrasts.values()),
                comparison={str(s): sum(r["comparison"] == s for r in contrasts.values()) for s in (-1, 0, 1)},
                zero_denominator=sum(r["ratio"] is None for r in contrasts.values()))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--authorized", action="store_true")
    args = parser.parse_args()
    output = args.output.resolve()
    if not args.authorized or output.is_relative_to(Path.cwd()) or output.exists():
        parser.error("Use a new approved output folder outside the repository")
    path = args.archive
    with path.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    cases = audit(path)
    contrasts = {case: paired([row[r] for r in ("gi", "lf", "sf")]) for case, row in cases.items()}
    result = aggregate(cases, contrasts)
    result["archive_sha256"] = digest
    output.mkdir(parents=True, exist_ok=False)
    for filename, body in (("summary", result), ("private_detail", {"cases": cases, "contrasts": contrasts})):
        (output / f"{filename}.json").write_text(json.dumps(body, indent=2, default=lambda v: v.item()), encoding="utf-8")
    print(json.dumps(result, default=lambda v: v.item()))


if __name__ == "__main__":
    main()
