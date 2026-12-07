"""Aggregate restricted local audits and render internal-only comparison figures."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np


def gap(row):
    return row["counts"][0] - row["counts"][2]


def quartiles(values):
    values = [v for v in values if v is not None]
    return np.quantile(values, [.25, .5, .75]).tolist() if values else None


def geometry(rows):
    measures = {
        "N6": [r["counts"][0] for r in rows],
        "foreground_pct": [100 * r["fraction"] for r in rows],
        "median_component_voxels": [np.median(r["sizes"]) if r["sizes"] else None for r in rows],
        "median_component_share_pct": [100 * np.median(r["sizes"]) / r["foreground"] if r["sizes"] else None for r in rows],
        "incident_component_pct": [100 * r["incident"] / r["counts"][0] if r["counts"][0] else None for r in rows],
        "voxel_contacts_per_component": [(r["edge_voxel_pairs"] + r["corner_voxel_pairs"]) / r["counts"][0]
                                        if r["counts"][0] else None for r in rows],
        "nearest_voxel": [r["nearest_voxel"] for r in rows],
        "count_gap": [gap(r) for r in rows],
    }
    incident_ranks = []
    for r in rows:
        sorted_sizes = np.sort(r["sizes"])
        if r["incident_sizes"]:
            x = np.array(r["incident_sizes"])
            ranks = (np.searchsorted(sorted_sizes, x, "left") + np.searchsorted(sorted_sizes, x, "right")) / (2 * len(sorted_sizes))
            incident_ranks.append(float(np.mean(ranks)))
    sizes26 = [s for r in rows for s in r["graphs"]["26"]["groups"] if s > 1]
    result = dict(n=len(rows), affected=sum(gap(r) > 0 for r in rows),
                  min_n6=min(r["counts"][0] for r in rows), max_n6=max(r["counts"][0] for r in rows),
                  nearest_n=sum(v is not None for v in measures["nearest_voxel"]),
                  min_nearest=min((v for v in measures["nearest_voxel"] if v is not None), default=None),
                  scan_boundary=sum(r["boundary_components"] > 0 for r in rows),
                  incident_rank=quartiles(incident_ranks), incident_rank_n=len(incident_ranks),
                  quartiles={k: quartiles(v) for k, v in measures.items()},
                  largest_group=max(sizes26, default=1), merged_group_quartiles=quartiles(sizes26),
                  groups18=sum(sum(s > 1 for s in r["graphs"]["18"]["groups"]) for r in rows),
                  groups26=len(sizes26), total26=sum(gap(r) for r in rows),
                  total18=sum(r["counts"][0] - r["counts"][1] for r in rows))
    for k in ("edge_pairs", "corner_pairs", "corner_only_pairs", "edge_voxel_pairs", "corner_voxel_pairs"):
        result[k] = sum(r[k] for r in rows)
    return result


def clustered(rows):
    clusters = {}
    for r in rows:
        clusters.setdefault(r["participant"], []).append(gap(r) > 0)
    units = list(clusters.values())
    counts = np.asarray([len(x) for x in units])
    hits = np.asarray([sum(x) for x in units])
    indices = np.random.default_rng(20261120).integers(len(units), size=(5000, len(units)))
    bootstrap = hits[indices].sum(1) / counts[indices].sum(1)
    loo = (hits.sum() - hits) / (counts.sum() - counts)
    return dict(participants=len(units), affected_participants=int((hits > 0).sum()),
                acquisition_weighted_ci95=np.quantile(bootstrap, [.025, .975]).tolist(),
                participant_weighted=float((hits / counts).mean()), leave_one_participant_out=[float(loo.min()), float(loo.max())])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prior-audit", required=True, type=Path)
    parser.add_argument("--metadata", required=True, type=Path)
    parser.add_argument("directory", type=Path)
    folder = parser.parse_args().directory.resolve()
    if folder.is_relative_to(Path.cwd()):
        parser.error("Use authorized storage outside the repository")
    usova = json.loads((folder / "usova.json").read_text())["rows"]
    ff = json.loads((folder / "folliclefinder.json").read_text())["rows"]
    r1, r2 = ([row[r] for row in usova] for r in ("r1", "r2"))
    groups = {"FollicleFinder": ff, "USOVA3D reader 1": r1, "USOVA3D reader 2": r2}
    recorded = {key: geometry(rows) for key, rows in groups.items()}
    for key in ("USOVA3D reader 1", "USOVA3D reader 2"):
        low, high = (recorded[key][k] for k in ("min_n6", "max_n6"))
        observed = {r["counts"][0] for r in groups[key]}
        for selection, overlap in (("range", [r for r in ff if low <= r["counts"][0] <= high]),
                                   ("exact_count", [r for r in ff if r["counts"][0] in observed])):
            recorded[f"FollicleFinder overlap {key} {selection}"] = dict(n=len(overlap), affected=sum(gap(r) > 0 for r in overlap))
    if len(usova) != 16 or len(ff) != 533:
        raise ValueError("Incomplete audit")
    prior = args.prior_audit
    archived = {r["acquisition"]: r for r in json.loads(prior.read_text())["records"]}
    if len(archived) != len(usova):
        raise ValueError("Prior audit has different coverage")
    for row in usova:
        for reader in ("r1", "r2"):
            old = archived[row["acquisition"]][reader]
            new = row[reader]
            if new["counts"] != old["counts"] or new["original_labels"] != old["original_positive_labels"]:
                raise ValueError("Cycle 10B annotation-level discrepancy")
            if new["foreground"] != old["foreground"] or not all(new["exact"]):
                raise ValueError("Cycle 10B foreground or exact recovery discrepancy")
    for key, reader in (("USOVA3D reader 1", r1), ("USOVA3D reader 2", r2)):
        recorded[key]["exact_maps"] = sum(all(r["exact"]) for r in reader)
        recorded[key]["labels"] = sum(r["original_labels"] for r in reader)
    paired_gaps = [abs(a["counts"][0] - b["counts"][0]) for a, b in zip(r1, r2, strict=True)]
    recorded["USOVA3D paired"] = dict(nonzero=sum(g > 0 for g in paired_gaps), median=float(np.median(paired_gaps)),
                                     max=max(paired_gaps), mean=float(np.mean(paired_gaps)))
    recorded["FollicleFinder clustering"] = clustered(ff)
    with args.metadata.open(newline="", encoding="utf-8-sig") as file:
        metadata = {r["acquisition_id"]: r for r in csv.DictReader(file)}
    if set(metadata) != {r["acquisition"] for r in ff}:
        raise ValueError("Metadata does not cover the native-grid result")
    quality = {}
    for row in ff:
        # The historical count table preserved the original blank category as Missing.
        category = metadata[row["acquisition"]]["image_quality"] or "missing"
        group = quality.setdefault(category, [0, 0])
        group[0] += 1
        group[1] += gap(row) != 0
    recorded["FollicleFinder quality n and affected"] = quality
    (folder / "aggregate.json").write_text(json.dumps(recorded, indent=2), encoding="utf-8")
    with (folder / "aggregate_geometry.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["cohort", "metric", "n_maps", "q1", "median", "q3"])
        for cohort, rows in groups.items():
            for metric, values in recorded[cohort]["quartiles"].items():
                n = recorded[cohort]["nearest_n"] if metric == "nearest_voxel" else len(rows)
                writer.writerow([cohort, metric, n, *values])
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.8), layout="constrained")
    colors = ("#245f78", "#c56b2c", "#763e79")
    for idx, (name, rows) in enumerate(groups.items()):
        for ax, values in zip(axes, ([r["counts"][0] for r in rows],
                                    [r["nearest_voxel"] for r in rows if r["nearest_voxel"] is not None],
                                    [gap(r) for r in rows])):
            values = np.sort(values)
            ax.step(values, np.arange(1, len(values) + 1) / len(values), where="post",
                    color=colors[idx], label=f"{name} (n={len(values)})")
    axes[0].set(xlabel="6-connected component count", ylabel="Cumulative fraction of maps")
    axes[1].set(xlabel="Minimum separation (voxel-index units)")
    axes[2].set(xlabel="Count difference (6 minus 26)")
    for ax in axes:
        ax.grid(axis="y", alpha=.2)
    axes[0].legend(fontsize=7)
    fig.suptitle("Native-grid geometry Â· internal research")
    fig.savefig(folder / "native_grid_geometry.pdf")
    fig.savefig(folder / "native_grid_geometry.png", dpi=300)
    print(json.dumps(recorded))


if __name__ == "__main__":
    main()
