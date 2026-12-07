"""Assemble the figure manifest from authorized existing summaries."""
import argparse
import csv
import json
from pathlib import Path


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def read_csv(path):
    with path.open(newline="", encoding="utf-8-sig") as file:
        return list(csv.DictReader(file))


def assemble(geometry, multi, usova, sizes, resampling, paired):
    group = geometry["FollicleFinder"]
    m = list(multi["experts"].values())
    u = list(usova["readers"].values())
    n, nm, nu = group["n"], multi["acquisitions"], usova["acquisitions"]
    thresholds = {}
    for prefix in ("A_", "B_"):
        thresholds[prefix] = [(float(row["threshold_mm"]), int(row["affected_acquisitions"]))
                              for row in sizes if row["protocol"].startswith(prefix)]
    if not thresholds["A_"] or [a for a, _ in thresholds["A_"]] != [a for a, _ in thresholds["B_"]]:
        raise ValueError("Filter threshold grids disagree")
    factors = (1.5, 2.0)
    by_method = {(float(row["factor"]), row["method"]): row for row in resampling}
    pairs = [[row for row in paired if float(row["spacing_factor"]) == f] for f in factors]
    pair_n = len(pairs[0])
    if not pair_n or any(len(rows) != len({row["participant_id"] for row in rows}) or len(rows) != pair_n
                         for rows in pairs) or len(paired) != 2 * pair_n:
        raise ValueError("Incomplete paired resampling comparison")
    if len(m) != 3 or len(u) != 2:
        raise ValueError("Unexpected reader counts")
    conventions = ("6", "18", "26")
    unchanged = [dict(labels=row["original_labels"],
                      exact=[row["reconstruction"][c]["exact_supports"] for c in conventions]) for row in u]
    # The manuscript superimposes the two USOVA3D reference lines.
    if any(v != row["labels"] for row in unchanged for v in row["exact"]):
        raise ValueError("USOVA3D fidelity does not match the figure design")
    up = usova["paired"]
    return {
        "schema_version": 1,
        "cohort_description": (
            f"Main FollicleFinder: {n} masks  \u2022  Supplement: {nm} acquisitions \u00d7 {len(m)} experts\n"
            f"USOVA3D training: {nu} acquisitions \u00d7 {len(u)} experts  \u2022  Five FollicleFinder images overlap"
        ),
        "sensitivity": {"affected": [group["affected"], *[v["affected"] for v in m + u]],
                        "totals": [n, *[nm] * len(m), *[nu] * len(u)]},
        "fidelity": {"folliclefinder": [
            dict(labels=row["labels"], exact=[row["by_connectivity"][c]["exact_supports"] for c in conventions])
            for row in m], "usova3d": unchanged},
        "stable_maps": [sum(row[key] for row in m) for key in ("stable_inexact", "all_exact", "affected")],
        "paired": [
            dict(mean_c=multi["mean_c"], mean_r=multi["mean_r"], larger=multi["comparison"]["-1"],
                 ties=multi["comparison"].get("0", 0), n=nm),
            dict(mean_c=up["mean_c"]["mean"], mean_r=up["mean_r"]["mean"], larger=up["lower"],
                 ties=up["equal"], n=nu)
        ],
        "filtering": {"diameter_mm": [a for a, _ in thresholds["A_"]],
                      "independent": [b for _, b in thresholds["A_"]],
                      "common": [b for _, b in thresholds["B_"]]},
        "resampling": {"n": pair_n, "changed": {
            method: [int(by_method[float(f), method]["count_changed"]) for f in factors]
            for method in ("nearest", "linear")},
            "larger_error": [sum(float(row["delta_count_error_linear_minus_nearest"]) > 0 for row in rows)
                             for rows in pairs]}
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("geometry", "multi", "usova", "sizes", "resampling", "paired", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    if args.output.resolve().is_relative_to(Path.cwd()):
        parser.error("Keep governed aggregate outputs outside the checkout")
    data = assemble(read_json(args.geometry), read_json(args.multi), read_json(args.usova),
                    read_csv(args.sizes), read_csv(args.resampling), read_csv(args.paired))
    with args.output.open("x", encoding="utf-8") as file:
        json.dump(data, file, indent=2)
        file.write("\n")


if __name__ == "__main__":
    main()
