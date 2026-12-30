"""Build the overview and the fixed-coverage comparison from the saved tables."""

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from make_figures import page, label, save, MUTED, INK, GREEN, D, ROOT


NAME = {
    "base": "AFV + extend",
    "pr3170": "AFV + PR 3170",
    "precise": "Precise",
    "balanced": "Balanced",
    "explore": "Explore",
    "tangent": "Geometry",
    "bilateral": "Bilateral",
}
COLORS = ["#b2683f", "#1f6878", "#057054"]
GROUPS = ["scroll3", "blind", "more5"]
LABELS = ["Scroll 3", "Scroll 5 · original", "Scroll 5 · additional"]


def overview(tab, dest):
    b = pd.read_csv(tab / "bridges.csv")
    b = b[(b.radius == 4) & (b.subset == "all")].set_index(["group", "method"])
    tiles = pd.read_csv(tab / "bridges_by_tile.csv")
    a = tiles[(tiles.subset == "all") & (tiles.group == "scroll3")].set_index(
        ["method", "tile"]
    )
    top = page(14, 8.2)
    label(
        top,
        0.047,
        0.933,
        "Do longer chains preserve the right fiber?",
        23,
        weight="bold",
    )
    label(
        top,
        0.048,
        0.868,
        "Scroll 3    /    Eight 512³ CT blocks    /    Same detected fragments and final cleanup",
        12,
        MUTED,
    )
    label(top, 0.65, 0.937, "●   AFV + PR 3170", 12, "#965228", "bold")
    label(top, 0.817, 0.937, "◆   FiberPath", 12, GREEN, "bold")
    positions = [0.224, 0.503, 0.717]
    fields = ["supported", "different", "unknown"]
    grid = [(180, 580, 100), (0, 18, 5), (0, 210, 50)]
    titles = ["Supported bridges", "Different IDs", "Unresolved"]
    agg = []
    for j, (x, field, (low, high, tick)) in enumerate(zip(positions, fields, grid)):
        before = a.loc["pr3170", field].sort_index()
        after = a.loc["balanced", field].reindex(before.index)
        ax = top.add_axes(
            [x, 0.307, (0.23 if j != 1 else 0.166), 0.406], facecolor="none"
        )
        y = np.arange(len(after))
        ax.set_axisbelow(True)
        ax.xaxis.grid(True, color="#d8e0db", lw=0.7)
        ax.hlines(y, before, after, lw=2, color="#99aea6")
        ax.scatter(
            before, y, s=68, marker="o", color=COLORS[0], edgecolors="#fff", zorder=3
        )
        ax.scatter(after, y, s=62, marker="D", color=GREEN, edgecolors="#fff", zorder=4)
        ax.set_xticks(np.arange(np.ceil(low / tick) * tick, high + 0.01, tick))
        ax.set_xlim(low - (high - low) * 0.035, high)
        ax.set_ylim(len(y) - 0.5, -0.5)
        ax.set_yticks([])
        ax.tick_params(axis="x", colors=MUTED, labelsize=10, length=0, pad=5)
        for sp in ax.spines.values():
            sp.set_visible(False)
        label(top, x, 0.786, titles[j], 14, INK, "bold")
        label(
            top,
            x,
            0.742,
            f"{before.sum():,}  →  {after.sum():,}",
            13,
            GREEN if j != 2 else "#995b25",
            "bold",
        )
        if j == 0:
            for i, k in enumerate(before.index):
                label(
                    top,
                    0.048,
                    0.713 - (i + 0.5) * 0.406 / len(y),
                    k[3:-4].replace("_", "  "),
                    10,
                    MUTED,
                    family="DejaVu Sans Mono",
                )
            label(top, 0.048, 0.786, "Block origin", 13, INK, "bold")
            label(
                top,
                0.048,
                0.742,
                "Z        Y        X",
                10.5,
                MUTED,
                family="DejaVu Sans Mono",
            )
    label(top, 0.048, 0.193, "What remains unresolved?", 12.5, INK, "bold")
    label(
        top,
        0.048,
        0.142,
        "Labels do not cover every fiber. Neither unresolved bridges nor same-ID shape or ordering failures count as supported.",
        11,
        MUTED,
    )
    label(
        top,
        0.048,
        0.095,
        "Same-ID failures rose from 126 to 134. The exported bridge count rose from 3,453 to 4,548.",
        11,
        MUTED,
    )
    label(
        top,
        0.048,
        0.045,
        "Source    /    WebKnossos annotations and CT from EduceLab-Scrolls    ·    4-voxel matching radius    ·    Balanced policy",
        9.5,
        MUTED,
    )
    save(top, dest / "blocks.png")


def tradeoffs(tab, dest):
    b = pd.read_csv(tab / "bridges.csv")
    b = b[(b.radius == 4) & (b.subset == "all")].set_index(["group", "method"])
    c = pd.read_csv(tab / "coverage.csv")
    c = c[c.span == 256].set_index(["group", "method"])
    order = ["base", "pr3170", "tangent", "precise", "balanced", "explore"]
    top = page(14, 8.5)
    label(
        top,
        0.047,
        0.938,
        "How much survives a 256-voxel continuity test?",
        22,
        weight="bold",
    )
    label(
        top,
        0.048,
        0.873,
        "Share of annotated intervals recovered by one exported curve. All methods see the same windows in each group.",
        12,
        MUTED,
    )
    for j, group in enumerate(GROUPS):
        x = 0.197 + j * 0.269
        z = c.loc[group].loc[order]
        label(top, x, 0.784, LABELS[j], 13.5, INK, "bold")
        label(top, x, 0.739, f"{int(z.n.iloc[0]):,} overlapping windows", 10.5, MUTED)
        ax = top.add_axes([x, 0.257, 0.228, 0.443], facecolor="none")
        y = np.arange(len(order))
        ax.set_axisbelow(True)
        ax.xaxis.grid(True, color="#d8e0db", lw=0.7)
        ax.set_xticks([0, 5, 10, 15, 20], [f"{x}%" for x in [0, 5, 10, 15, 20]])
        ax.set_xlim(0, 24)
        ax.set_ylim(len(y) - 0.5, -0.5)
        ax.set_yticks([])
        ax.tick_params(axis="x", colors=MUTED, labelsize=9, length=0, pad=3)
        for sp in ax.spines.values():
            sp.set_visible(False)
        for i, m in enumerate(order):
            color = (
                GREEN if m == "balanced" else COLORS[0] if m == "pr3170" else "#809690"
            )
            value = 100 * z.loc[m, "rate"]
            ax.barh(i, value, color=color, height=0.49)
            ax.text(
                value + 0.42,
                i,
                f"{value:.1f}",
                fontsize=10.5,
                color=INK,
                va="center",
                weight="bold",
            )
            if j == 0:
                label(
                    top,
                    0.048,
                    0.70 - (i + 0.5) * 0.443 / len(order),
                    NAME[m],
                    11.5,
                    color if m in ("pr3170", "balanced") else INK,
                    "bold" if m in ("balanced", "pr3170") else "normal",
                )
    label(top, 0.048, 0.15, "Higher coverage can come at a cost.", 12, INK, "bold")
    label(
        top,
        0.048,
        0.103,
        "On Scroll 3 the broad Explore policy yields 93 different-ID bridges and 1,413 unresolved cases, versus 51 and 936 for Balanced.",
        10.8,
        MUTED,
    )
    label(
        top,
        0.048,
        0.05,
        "Source    /    EduceLab-Scrolls and Vesuvius Challenge    ·    Repeated, overlapping windows are correlated. See the paired block intervals.",
        9.5,
        MUTED,
    )
    save(top, dest / "coverage.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tables", type=Path, default=D / "tables")
    parser.add_argument("--out", type=Path, default=ROOT / "figures")
    args = parser.parse_args()
    overview(args.tables, args.out)
    tradeoffs(args.tables, args.out)
