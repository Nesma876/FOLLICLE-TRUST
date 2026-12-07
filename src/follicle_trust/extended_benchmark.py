"""Run a synthetic smoke benchmark or a locally authorized manifest."""
import argparse
import csv
import hashlib
import json
from importlib.metadata import version
from pathlib import Path
import subprocess
import sys

ROOT = Path.cwd()

import numpy as np

from .benchmark import (NEIGHBORS, aggregate_instance_descriptors, benchmark, instance_metrics,
                       common_grid, label, paired, robustness, summarize)
from .datasets.vtk import load_case, read_manifest


def synthetic_cases():
    for index in range(3):
        first = np.zeros((12, 12, 12), np.int32)
        first[3:7, 3:7, 3:7] = 4
        first[7:10, 7:10, 7:10] = 9
        second = first.copy()
        if index == 1:
            second[second == 9] = 0
        elif index == 2:
            second[6, 6, 7] = 4
        yield dict(volume=f"phantom-{index}", participant=f"phantom-{index}"), (0.4, 0.5, 0.6), [
            ("r1", first, "instance", {}), ("r2", second, "instance", {})]


def write_csv(path, rows):
    if not rows:
        return
    keys = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, keys)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: json.dumps(v) if isinstance(v, (list, dict)) else v for k, v in row.items()})


def run(out, config, manifest=None, root=None):
    row_sets = {}
    endpoints = {}

    def record(name, **row):
        row_sets.setdefault(name, []).append(row)

    def endpoint(name, value, group):
        endpoints.setdefault(name, []).append((value, group))

    def audited_cases():
        seen = set()
        for row in read_manifest(manifest, root):
            case = {k: row[k] for k in ("volume", "participant")}
            try:
                spacing, inventory, annotations, exclusions = load_case(root, row)
            except (OSError, TypeError, ValueError, KeyError, OverflowError) as error:
                record("exclusion_log", **case, reason=str(error))
                continue
            record("dataset_inventory", **case, **inventory)
            digest = inventory["image_content_sha256"]
            if digest in seen:
                record("exclusion_log", **case, reason="Duplicate image payload")
                continue
            seen.add(digest)
            for exclusion in exclusions:
                record("exclusion_log", **case, **exclusion)
            yield case, spacing, annotations

    for case, spacing, annotations in audited_cases() if manifest else synthetic_cases():
        native, morphometry = {}, {}
        for rater, reference, encoding, qc in annotations:
            key = dict(**case, rater=rater)
            record("annotation_summary", **key, encoding=encoding, **qc)
            mask = reference > 0
            counts, rows, components, links = benchmark(mask, spacing, config["diameter_mm"])
            native[rater] = counts
            record("common_grid", **key, **common_grid(mask, spacing, config["common_grid_mm"]))
            for c in NEIGHBORS:
                diameters = [obj["diameter_mm"] for obj in components if obj["connectivity"] == c]
                morphometry[rater, c] = (float(mask.sum() * np.prod(spacing)),
                                         float(np.median(diameters)) if diameters else None)
            endpoint(f"{rater}_affected", counts[0] != counts[2], case["participant"])
            endpoint(f"{rater}_abs_delta", abs(counts[0] - counts[2]), case["participant"])
            for name, items in (("connectivity_benchmark", rows), ("components", components),
                                ("connectivity_correspondence", links),
                                ("resampling_robustness", robustness(mask, spacing, config))):
                for item in items:
                    record(name, **key, **item)
            descriptors = aggregate_instance_descriptors(label(mask, 6), spacing, config["radius_mm"])
            record("dci_efi", **key, descriptors=descriptors)
            if encoding == "instance":
                for c in NEIGHBORS:
                    for item in instance_metrics(reference, label(mask, c), spacing, config["iou"]):
                        record("instance_reconstruction_validation", **key, connectivity=c, **item)
                        endpoint(f"{rater}_{c}_iou{item['iou_threshold']}_mae", item["absolute_count_error"],
                                 case["participant"])
        if {"r1", "r2"} <= native.keys():
            result = paired(native["r1"], native["r2"])
            for c in NEIGHBORS:
                v1, d1 = morphometry["r1", c]
                v2, d2 = morphometry["r2", c]
                record("paired_morphometry", **case, connectivity=c, foreground_r1_mm3=v1, foreground_r2_mm3=v2,
                       foreground_difference_mm3=v1 - v2, median_diameter_r1_mm=d1, median_diameter_r2_mm=d2,
                       median_diameter_difference_mm=d1 - d2 if d1 is not None and d2 is not None else None)
            factorial = {f"{rater}_n{c}": n for rater, counts in native.items() for c, n in zip(NEIGHBORS, counts)}
            record("inter_rater_variability", **case, **factorial, **{f"r{c}": result[f"r{c}"] for c in NEIGHBORS})
            record("computational_vs_annotation_variability", **case, **result)
            for name in ("mean_c", "mean_r", "difference", "absolute_difference", "interaction", "zero_denominator", "ratio"):
                if result[name] is not None:
                    endpoint(name, result[name], case["participant"])
            for relation in ("greater", "equal", "lower"):
                endpoint(f"fraction_{relation}", result["comparison"] == relation, case["participant"])

    for name, rows in row_sets.items():
        write_csv(out / f"{name}.csv", rows)
    summary = {name: summarize(*zip(*pairs), config) for name, pairs in endpoints.items()}
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return {name: len(rows) for name, rows in row_sets.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--authorized", action="store_true")
    args = parser.parse_args()
    real = args.manifest is not None or args.data_root is not None
    if real and (not args.manifest or not args.data_root or not args.authorized):
        parser.error("Real mode requires an authorized training manifest and source root")
    out = args.out.resolve()
    if real and (out.is_relative_to(ROOT) or out.is_relative_to(args.data_root.resolve())):
        parser.error("Store restricted outputs outside the repository and source dataset")
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        parser.error("Use an empty output directory to avoid stale results")
    config_path = ROOT / "configs/extended_benchmark.json"
    config_bytes = config_path.read_bytes()
    config = json.loads(config_bytes)
    rows = run(out, config, args.manifest, args.data_root)
    git = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True, capture_output=True)
    tracked_inputs = [config_path, *sorted(Path(__file__).parent.rglob("*.py"))]
    log = dict(mode="authorized_training" if real else "synthetic", git_commit=git.stdout.strip() or None,
               configuration_sha256=hashlib.sha256(config_bytes).hexdigest(), seed=config["seed"], rows=rows,
               python=sys.version, versions={p: version(p) for p in ("numpy", "scipy", "pandas", "pydicom", "matplotlib")},
               sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in tracked_inputs},
               data_manifest_sha256=hashlib.sha256(args.manifest.read_bytes()).hexdigest() if real else None)
    (out / "run.json").write_text(json.dumps(log, indent=2), encoding="utf-8")
    print(f"Executed {log['mode']} mode. Output row counts: {rows}")


if __name__ == "__main__":
    main()
