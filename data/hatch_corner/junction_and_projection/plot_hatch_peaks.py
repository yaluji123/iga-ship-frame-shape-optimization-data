"""Draw the registered deck-junction and coaming-root peak panels."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

# Match the stress path panels at the manuscript placement width.
PEAK_TEXT_SIZE = 6.93

CASES = (
    ("initial", "Initial", "#596874", "o", "Initial"),
    ("axis_100", "Axis\n100", "#a37610", "^", "Axis, 100 mm"),
    ("local_100", "Local\n100", "#067965", "D", "Local, 100 mm"),
    ("axis_200", "Axis\n200", "#a74b33", "v", "Axis, 200 mm"),
    ("local_200", "Local\n200", "#175d88", "s", "Local, 200 mm"),
)


def save(fig, output, name, tight=False):
    options = {"bbox_inches": "tight", "pad_inches": .04} if tight else {}
    fig.savefig(output / (name + ".pdf"), **options)
    fig.savefig(output / (name + ".png"), dpi=440, **options)
    plt.close(fig)


def plot_panel(values, metric, limits, y_ticks, output, letter):
    fig, ax = plt.subplots(figsize=(2.90, 1.99))
    fig.subplots_adjust(left=.204, right=.977, bottom=.318, top=.96)
    for x, (key, _, color, marker, _) in enumerate(CASES):
        y_coarse, y_fine = [float(values[key, h][metric]) for h in (32.5, 16.25)]
        ax.plot([x, x], [y_coarse, y_fine], color=color, alpha=.62, lw=.8, zorder=3)
        for y, solid in ((y_coarse, False), (y_fine, True)):
            ax.plot(x, y, marker=marker, color=color, markerfacecolor=color if solid else "white",
                    markeredgewidth=.95, markersize=5.1, linestyle="none", zorder=4)
    ax.set(xlim=(-.48, 4.48), ylim=limits, yticks=y_ticks,
           ylabel="von Mises stress (MPa)", xlabel="Design, seat limit (mm)")
    ax.xaxis.label.set_fontsize(PEAK_TEXT_SIZE)
    ax.yaxis.label.set_fontsize(PEAK_TEXT_SIZE)
    ax.set_xticks(range(len(CASES)), [spec[1] for spec in CASES], fontsize=PEAK_TEXT_SIZE)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#d9dee3", linewidth=.55)
    ax.tick_params(axis="x", length=0, pad=3)
    ax.tick_params(axis="y", length=2, pad=3, labelsize=PEAK_TEXT_SIZE)
    save(fig, output, f"Figure_07{letter}_panel")


def draw_key(output):
    fig, ax = plt.subplots(figsize=(5.52, .40))
    ax.set_axis_off()
    keys = [Line2D([], [], color=c, lw=1.3, marker=m, markersize=4, markerfacecolor="white", label=tag)
            for _, _, c, m, tag in CASES]
    ax.legend(handles=keys, loc="center", ncol=5, frameon=False, handlelength=1.55,
              columnspacing=1.05, handletextpad=.33, borderaxespad=0, fontsize=8.0,
              bbox_to_anchor=(.50, .78))
    fig.text(.5, .18, "16.25 mm mesh   lines in (c,d), filled symbols in (e,f)     32.5 mm mesh   open symbols",
             ha="center", va="center", fontsize=7.7)
    save(fig, output, "Figure_07_key")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--peaks", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.8,
                         "axes.labelsize": 8.8, "axes.linewidth": .65, "pdf.fonttype": 42})
    with args.peaks.open(encoding="utf8", newline="") as f:
        values = {(r["shape"], float(r["corner_size_mm"])): r for r in csv.DictReader(f)}
    plot_panel(values, "deck_joint_peak_MPa", (65, 82), (65, 70, 75, 80), args.output, "e")
    plot_panel(values, "coaming_root_peak_MPa", (125, 164), (130, 140, 150, 160), args.output, "f")
    draw_key(args.output)


if __name__ == "__main__":
    main()
