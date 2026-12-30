"""Render the real CT comparisons from scored, sealed predictions. No synthesis."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from functools import lru_cache
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib import patheffects as fx
from matplotlib.collections import LineCollection
from matplotlib.colors import to_rgba
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fiberpath.data import CACHE, select, tracks, volume, cumulative, resample
from fiberpath.review import axes, sample_xyz
from fiberpath.reference_links import unpack

PAPER, INK, MUTED, GREEN = "#faf9f4", "#112e34", "#486060", "#006552"
GOLD, CYAN, WHITE, PINK = "#ffc152", "#6df5ed", "#fbfffe", "#fc89c4"
D = CACHE / "trials" / "december"
ROOT = Path(__file__).resolve().parents[1]

# Fixed post-scoring case catalog. Locations index the saved, cleaned export.
HITS = [
    ("s3_00994_00494_01994_512", "balanced", 564, 1, "Scroll 3   /   Demo region"),
    (
        "s3_00994_01994_00494_512",
        "balanced",
        21,
        0,
        "Scroll 3   /   Within a 40-voxel search radius",
    ),
    ("s5_07994_01994_05494_512", "balanced", 429, 0, "Scroll 5   /   Original set"),
    ("s5_08994_02994_03994_512", "balanced", 197, 1, "Scroll 5   /   Additional set"),
]
LIMITS = [
    (
        "s3_01994_01994_01494_512",
        "balanced",
        16,
        1,
        "Different flank IDs   /   109 and 169",
    ),
    (
        "s3_04494_00994_01494_512",
        "balanced",
        590,
        0,
        "Same ID   /   Path exceeds the 4-voxel limit",
    ),
    (
        "s3_02994_02494_01994_512",
        "balanced",
        373,
        0,
        "Unknown   /   Neither flank can be assigned",
    ),
    (
        "s3_01994_01494_00994_512",
        "pr3170",
        204,
        0,
        "Missed connection   /   PR 3170 succeeds",
    ),
]


def page(w, h):
    return plt.figure(figsize=(w, h), facecolor=PAPER)


def label(
    fig,
    x,
    y,
    s,
    size=11,
    color=INK,
    weight="normal",
    align="left",
    family="DejaVu Sans",
):
    return fig.text(
        x,
        y,
        s,
        va="center",
        ha=align,
        color=color,
        fontsize=size,
        fontweight=weight,
        family=family,
    )


def save(fig, output):
    output.parent.mkdir(exist_ok=True, parents=True)
    fig.savefig(
        output,
        dpi=145,
        facecolor=fig.get_facecolor(),
        metadata={"Software": "FiberPath"},
    )
    plt.close(fig)
    print(output.name, flush=True)


def segments(p, gaps):
    length = cumulative(p)
    t = np.linspace(0, length[-1], max(2, 1 + int(np.ceil(length[-1] * 2))))
    q = resample(p, t)
    center = (t[1:] + t[:-1]) * 0.5
    mask = np.zeros(len(center), bool)
    for i, j in gaps:
        mask |= (center >= length[i]) & (center <= length[j])
    return q, mask


def matched(root, name, tips):
    """Same display filter for all methods. Include a curve if near either chosen end."""
    chosen = []
    for obj in unpack(root / (name + ".npz")):
        p = obj["points"]
        if np.any((p.max(0) < tips.min(0) - 4) | (p.min(0) > tips.max(0) + 4)):
            continue
        q, m = segments(p, obj["gaps"])
        if np.min(np.linalg.norm(q[:, None] - tips[None], axis=2)) <= 3.0:
            chosen.append((q, m))
    return chosen


def stroke(ax, xyz, colors, center, frame, width, depth):
    v = (xyz - center) @ frame
    x = np.stack((v[:-1, :2], v[1:, :2]), axis=1)
    off = np.abs(v[:-1, 2] + v[1:, 2]) / 2
    a = np.interp(off, [0, 2, depth, depth + 4], [1.0, 0.97, 0.52, 0.0])
    keep = (a > 0.03) & (np.abs(v[:-1, 1]) < ax.get_ylim()[0] + 1)
    if not keep.any():
        return
    if type(colors) == str:
        rgba = np.broadcast_to(to_rgba(colors), (len(a), 4)).copy()
    else:
        rgba = np.where(colors[:, None], to_rgba(GOLD), to_rgba(CYAN))
    rgba[:, 3] = a
    shadow = np.array(rgba)
    shadow[:, :3] = np.array([0.02, 0.06, 0.09])
    for c, w in ((shadow, width + 1.5), (rgba, width)):
        ax.add_collection(
            LineCollection(x[keep], colors=c[keep], linewidths=w, capstyle="round")
        )


def plate(out, spec, failure=False):
    alltiles = {
        t.key: t for group in ("scroll3", "blind", "more5") for t in select(group)
    }
    g = pd.read_csv(D / "scores/gaps.csv")
    g = g[g.radius == 4].set_index(["tile", "method", "trace", "bridge"]).sort_index()
    fig = page(15.4, 10.55)
    label(
        fig,
        0.033,
        0.956,
        "FiberPath    /    "
        + (
            "Failure cases and abstentions"
            if failure
            else "Repairing real breaks in detected fibers"
        ),
        22,
        weight="bold",
    )
    label(
        fig,
        0.034,
        0.914,
        "Same CT plane in each row. Cyan shows surviving fiber lines. Gold marks bridges. The orange ticks locate the selected gap.",
        11.8,
        MUTED,
    )
    cols = [
        "Raw CT",
        "Assigned reference",
        "AFV + extend",
        "AFV + PR 3170",
        "FiberPath",
    ]
    lefts = 0.033 + np.arange(5) * 0.188
    for x, s in zip(lefts, cols):
        label(fig, x, 0.859, s, 12, GREEN if s == "FiberPath" else INK, "bold")
    rows = []
    for r, (key, m, tr, k, caption) in enumerate(spec):
        row = g.loc[key, m, tr, k]
        tile = alltiles[key]
        ct = volume(tile)
        root = D / "predictions/links" / key
        main = unpack(root / (m + ".npz"))[tr]
        i, j = main["gaps"][k]
        bridge = main["points"][i : j + 1].astype(float)
        tips = bridge[[0, -1]]
        center = tips.mean(0)
        t, u, v = axes(ct, bridge)
        frame = np.stack([t, u, v], axis=1)
        radius = max(47.0, row.length / 2 + 26)
        extent = radius * 0.49
        a = np.linspace(-radius, radius, 621)
        b = np.linspace(-extent, extent, 305)
        plane = center + t * a[None, :, None] + u * b[:, None, None]
        image = sample_xyz(ct, plane)
        low, high = np.percentile(image, [0.6, 99.7])
        keys = list(
            dict.fromkeys(
                int(val) for val in (row.left_id, row.right_id) if not pd.isna(val)
            )
        )
        refs = [(idx, p[:, ::-1]) for idx, p in tracks(tile) if idx in keys]
        y = 0.806 - r * 0.1935
        label(fig, 0.033, y, caption, 11.2, GREEN if not failure else "#853b21", "bold")
        metric = f"gap {row.length:.1f} vox"
        if np.isfinite(row.hd95):
            metric += f"    /    HD95 {row.hd95:.2f}"
        label(
            fig,
            0.967,
            y,
            metric + "    /    " + key + f"   #{tr}.{k}",
            9.3,
            MUTED,
            align="right",
            family="DejaVu Sans Mono",
        )
        meta = dict(
            tile=key,
            method=m,
            trace=tr,
            gap=k,
            length=row.length,
            kind=row.kind,
            supported=row.supported,
            hd95=row.hd95,
            left_id=row.left_id,
            right_id=row.right_id,
        )
        for col, x in enumerate(lefts):
            ax = fig.add_axes([x, y - 0.149, 0.1825, 0.13])
            ax.imshow(
                image,
                cmap="gray",
                extent=[-radius, radius, extent, -extent],
                vmin=low,
                vmax=high,
                aspect="auto",
            )
            ax.set_xlim(-radius, radius)
            ax.set_ylim(extent, -extent)
            ax.axis("off")
            for p in (-row.length / 2, row.length / 2):
                ax.plot(
                    [p, p],
                    [-extent, -extent * 0.87],
                    lw=2,
                    color=GOLD,
                    solid_capstyle="butt",
                )
            if col == 0:
                pos = -radius * 0.9
                ax.plot(
                    [pos, pos + 10],
                    [0.78 * extent] * 2,
                    color=WHITE,
                    lw=1.6,
                    path_effects=[
                        fx.Stroke(linewidth=3.2, foreground="#15201f"),
                        fx.Normal(),
                    ],
                )
                ax.text(
                    pos,
                    0.64 * extent,
                    "10 vox",
                    color=WHITE,
                    fontsize=7.2,
                    path_effects=[
                        fx.Stroke(linewidth=1.6, foreground="#13201f"),
                        fx.Normal(),
                    ],
                )
            if col == 1:
                for h, (idx, q) in enumerate(refs):
                    stroke(ax, q, [WHITE, PINK][h], center, frame, 1.32, 7)
                if not refs:
                    ax.text(
                        0.04,
                        0.08,
                        "Unassigned",
                        transform=ax.transAxes,
                        color=WHITE,
                        fontsize=8.5,
                        bbox=dict(facecolor=INK, pad=3, alpha=0.84, edgecolor="none"),
                    )
            if col >= 2:
                meth = ["base", "pr3170", "balanced"][col - 2]
                lines = matched(root, meth, tips)
                meta[meth + "_displayed"] = len(lines)
                for q, msk in lines:
                    stroke(ax, q, msk, center, frame, 1.65, 7)
                if not lines:
                    ax.text(
                        0.04,
                        0.08,
                        "No line near tips",
                        transform=ax.transAxes,
                        color=WHITE,
                        fontsize=8.5,
                        bbox=dict(facecolor=INK, pad=3, alpha=0.84, edgecolor="none"),
                    )
        rows.append(meta)
    label(
        fig,
        0.034,
        0.042,
        "Lines within 3 voxels of either tip are projected onto the same plane and fade with depth. The quantitative test uses full 3D paths.",
        10.4,
        MUTED,
    )
    label(
        fig,
        0.034,
        0.016,
        "Illustrations chosen after scoring.  CT and references from EduceLab-Scrolls and Vesuvius Challenge.  CC BY-NC 4.0",
        9,
        MUTED,
    )
    save(fig, out / ("limits.png" if failure else "repairs.png"))
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=ROOT / "figures")
    args = ap.parse_args()
    rows = plate(args.out, HITS) + plate(args.out, LIMITS, True)
    pd.DataFrame(rows).to_csv(args.out / "cases.csv", index=False, lineterminator="\n")


if __name__ == "__main__":
    main()
