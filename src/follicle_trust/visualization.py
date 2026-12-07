"""Render the CMPB figures using a supplied cohort-level manifest."""
import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

BLUE, GREEN, ORANGE = "#225872", "#48796d", "#b86138"


def save(fig, out, name):
    figure_id = name.split("_", 1)[0].removeprefix("fig")
    fig.savefig(out / f"Figure_{figure_id}.pdf")
    plt.close(fig)


def workflow(cohort=""):
    fig, ax = plt.subplots(figsize=(7.5, 3.9), layout="constrained")
    ax.axis("off")
    def node(x, y, title, body, color):
        ax.text(x, y, title, ha="center", va="center", color=color, weight="bold", transform=ax.transAxes)
        ax.text(x, y-.048, body, ha="center", va="top", transform=ax.transAxes)
    def arrow(x, y0, y1):
        ax.annotate("", (x,y1), (x,y0), xycoords=ax.transAxes,
                    arrowprops={"arrowstyle":"->","color":"#627486","lw":1.2})
    node(.5,.96,"Annotation inputs","Semantic masks, retained IDs and paired readers",BLUE)
    arrow(.5,.85,.77)
    node(.5,.73,"Native reconstruction","Unchanged foreground → 6, 18 and 26 neighbours",BLUE)
    for x, title, body, color in [
        (.16,"Stability","Compare counts across\nconnectivities",BLUE),
        (.50,"Instance fidelity","Compare the partition\nwith retained IDs",GREEN),
        (.84,"Annotation variability","Compare reader counts\nat fixed connectivity",ORANGE),
    ]:
        arrow(x,.59,.48)
        node(x,.43,title,body,color)
    ax.text(.5,.17,cohort,
            ha="center", va="top", transform=ax.transAxes, fontsize=9)
    return fig

def synthetic_merge(b):
    b.axis("off")
    b.set(xlim=(0, 6), ylim=(0, 3.4), title="Synthetic: face-touching instances")
    for x, c in ((.25, BLUE), (1.05, ORANGE)):
        b.add_patch(plt.Rectangle((x, 1.46), .8, .52, color=c))
    b.text(1.05, 1.08, "Two reference\ninstances", ha="center", va="top", fontsize=9)
    for y, c in ((2.65, 6), (1.72, 18), (.79, 26)):
        b.annotate("", (3.15,y), (1.93,1.72), arrowprops={"arrowstyle":"->","color":"#627486"})
        b.add_patch(plt.Rectangle((3.22,y-.24), 1.5,.48, color=GREEN))
        b.text(4.9,y,f"{c}: one",va="center",fontsize=9)


def render(data, out):
    if data["schema_version"] != 1:
        raise ValueError("Unsupported aggregate manifest schema")
    out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "pdf.fonttype": 42, "axes.titleweight": "bold"})
    save(workflow(data["cohort_description"]), out, "fig1_framework")

    fig, ax = plt.subplots(figsize=(8, 3.65), layout="constrained")
    counts = data["sensitivity"]["affected"]
    totals = data["sensitivity"]["totals"]
    names = ["FollicleFinder main", "Supplement expert 1", "Supplement expert 2",
             "Supplement expert 3", "USOVA3D expert 1", "USOVA3D expert 2"]
    widths = 100 * np.array(counts) / totals
    ax.barh(names, widths, color=[BLUE]+[ORANGE]*3+[GREEN]*2)
    for i, (n, d, w) in enumerate(zip(counts, totals, widths)):
        ax.text(w+2, i, f"{n}/{d}", va="center")
    ax.set(xlim=(0, 116), xlabel="Count-sensitive masks (%)",
           )
    ax.invert_yaxis()
    save(fig, out, "fig2_contacts")

    fig, ax = plt.subplots(figsize=(7.8, 3.4), layout="constrained")
    cs = ("6", "18", "26")
    for i, row in enumerate(data["fidelity"]["folliclefinder"], 1):
        total = row["labels"]
        ax.plot(cs, [n / total for n in row["exact"]], "o-",
                label=f"Supplement E{i} (n={total})", color=[BLUE, ORANGE, "#6a5490"][i-1])
    u1, u2 = data["fidelity"]["usova3d"]
    ax.plot(cs, [n / u1["labels"] for n in u1["exact"]], "s--",
            label=f"USOVA3D E1 ({u1['labels']}) and E2 ({u2['labels']})", color=GREEN)
    ax.set(xlabel="Voxel neighbours", ylabel="Exactly recovered fraction", ylim=(0, 1.07))
    ax.legend(loc="lower left", frameon=False, ncol=2)
    save(fig, out, "fig3_fidelity")

    fig, (a, b) = plt.subplots(1, 2, figsize=(7.8, 3.0), layout="constrained")
    names = ["Stable and inexact", "Stable and exact", "Sensitive"]
    a.barh(names, data["stable_maps"], color=[ORANGE, GREEN, BLUE])
    for i, n in enumerate(data["stable_maps"]):
        a.text(n+.2, i, str(n), va="center")
    a.set(xlim=(0, 13), xlabel="Annotation maps", title=f"Observed: {sum(data['stable_maps'])} expert maps")
    a.invert_yaxis()
    synthetic_merge(b)
    save(fig, out, "fig4_stability")

    fig, axes = plt.subplots(1, 2, figsize=(8, 3.6), sharey=True, layout="constrained")
    for ax, title, cohort in zip(axes, ("FollicleFinder supplement", "USOVA3D training subset"),
                                 data["paired"], strict=True):
        values = (cohort["mean_c"], cohort["mean_r"])
        note = f"Reader gap larger: {cohort['larger']}/{cohort['n']}"
        if cohort["ties"]:
            note += f"  |  Ties: {cohort['ties']}/{cohort['n']}"
        bars = ax.bar([0, 1], values, color=[BLUE, GREEN], width=.63)
        ax.bar_label(bars, labels=[f"{v:.2f}" for v in values], padding=3)
        ax.set(xticks=[0, 1], xticklabels=["Computational", "Inter-annotation"], title=title, ylim=(0, 9.5))
        ax.text(.5, -.20, note, ha="center", transform=ax.transAxes, fontsize=9)
    axes[0].set_ylabel("Descriptive mean (objects)")
    save(fig, out, "fig5_paired")

    fig, (a, b) = plt.subplots(1, 2, figsize=(8, 3.3), layout="constrained")
    a.plot(data["filtering"]["diameter_mm"], data["filtering"]["common"],
           "o-", color=BLUE)
    a.set(xlabel="Equivalent diameter threshold (mm)", ylabel=f"Affected acquisitions / {totals[0]}",
          title="Common-mask filtering", ylim=(0, 200))
    for i, (method, color) in enumerate((("nearest", GREEN), ("linear", ORANGE))):
        b.bar(np.arange(2)+(i-.5)*.28, data["resampling"]["changed"][method],
              .28, label=method.title(), color=color)
    b.set(xticks=[0, 1], xticklabels=["1.5", "2.0"], xlabel="Round-trip factor",
          ylabel=f"Changed counts / {data['resampling']['n']}", ylim=(0, 29), title="Binary resampling")
    b.legend(frameon=False)
    save(fig, out, "fig6_robustness")

    fig, ax = plt.subplots(figsize=(7.3, 3.1), layout="constrained")
    for key, name, color in (("independent", "Independent filters", BLUE),
                             ("common", "Common-mask filtering", ORANGE)):
        ax.plot(data["filtering"]["diameter_mm"], data["filtering"][key], "o-", label=name, color=color)
    ax.set(xlabel="Equivalent diameter threshold (mm)", ylabel=f"Affected acquisitions / {totals[0]}")
    ax.legend(frameon=False)
    save(fig, out, "figS1_thresholds")
    fig, ax = plt.subplots(figsize=(7, 3.25), layout="constrained")
    n_worse = data["resampling"]["larger_error"]
    bars = ax.bar(["1.5", "2.0"], n_worse, color=BLUE, width=.55)
    ax.bar_label(bars, labels=[f"{n}/{data['resampling']['n']}" for n in n_worse], padding=4)
    ax.set(xlabel="Round-trip factor", ylabel="Larger absolute count error\nwith linear interpolation", ylim=(0, 12))
    save(fig, out, "figS2_dice_counts")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path, nargs="?")
    parser.add_argument("--illustrations", action="store_true", help="Render only the data-free diagrams")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.illustrations:
        if args.manifest is not None:
            parser.error("The illustrations use no aggregate manifest")
        args.output.mkdir(parents=True, exist_ok=True)
        save(workflow(), args.output, "workflow")
        fig, axis = plt.subplots(figsize=(4.8, 3), layout="constrained")
        synthetic_merge(axis)
        save(fig, args.output, "synthetic-merge")
        return
    if args.manifest is None:
        parser.error("Provide a figure manifest or --illustrations")
    with args.manifest.open(encoding="utf-8") as file:
        render(json.load(file), args.output)


if __name__ == "__main__":
    main()
