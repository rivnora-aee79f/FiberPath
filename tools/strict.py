"""Post hoc stress tests on sealed outputs. No effect on the primary outcome.

Drop whole chains if any exported bridge disagrees with the reference.
Additionally exclude all unresolved chains, and score the surviving curves
on exactly the same windows. This is a diagnostic using labels, not a filter
that can be applied to a new scan.
"""

from pathlib import Path
import sys
import argparse
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fiberpath.experiment import verify, real_tiles, CACHE
from fiberpath.evaluation import AnchorIndex, window_test
from fiberpath.reference_links import unpack


def measure(d):
    groups = verify(d)
    src = d / "scores"
    gaps = pd.read_csv(src / "gaps.csv")
    gaps = gaps[gaps.radius == 4].copy()
    w = pd.read_csv(src / "windows.csv")
    wkey = ["group", "tile", "method"]
    gidx = {k: a for k, a in gaps.groupby(wkey)}
    widx = {k: a for k, a in w.groupby(wkey)}
    table = []
    matched = []
    for group, t in real_tiles(groups):
        idx = AnchorIndex(t)
        loc = d / "predictions" / "links" / t.key
        for m in [
            "chains",
            "base",
            "pr3170",
            "precise",
            "balanced",
            "tangent",
            "explore",
        ]:
            seq = unpack(loc / (m + ".npz"))
            k = (group, t.key, m)
            g = gidx.get(k, gaps.iloc[:0])
            if sum(len(a["gaps"]) for a in seq) != len(g):
                raise ValueError("Missing rows")
            for subset, s in [
                ("interior_at_most_40", g[(g.edge >= 40) & (g.length <= 40)]),
                (
                    "interior_20_to_40",
                    g[(g.edge >= 40) & (g.length >= 20) & (g.length <= 40)],
                ),
                ("at_most_40", g[g.length <= 40]),
            ]:
                matched.append(
                    dict(
                        group=group,
                        tile=t.key,
                        method=m,
                        subset=subset,
                        n=len(s),
                        supported=int(s.supported.sum()),
                        different=int((s.kind == "different").sum()),
                        unknown=int((s.kind == "unknown").sum()),
                        same_but_failed=int(
                            ((s.kind == "same") & (s.supported == 0)).sum()
                        ),
                    )
                )
            ref = widx[k].set_index(["id", "start", "span"]).ok.sort_index()
            for what, bad in [
                ("all", set()),
                ("no_mismatch", set(g[g.kind == "different"].trace)),
                ("every_join_supported", set(g[g.supported == 0].trace)),
            ]:
                keep = [obj for j, obj in enumerate(seq) if j not in bad]
                if what == "all":
                    y = ref.copy()
                else:
                    y = (
                        pd.DataFrame(window_test(idx, keep))
                        .set_index(["id", "start", "span"])
                        .ok.sort_index()
                    )
                    if not y.index.equals(ref.index) or (y > ref).any():
                        raise ValueError("Changed window list or non-monotone result")
                for span, part in y.groupby(level="span"):
                    table.append(
                        dict(
                            group=group,
                            tile=t.key,
                            method=m,
                            filter=what,
                            span=span,
                            kept=len(keep),
                            chains=len(seq),
                            n=len(part),
                            ok=int(part.sum()),
                        )
                    )
        print("Checked", t.key, flush=True)
    out = d / "tables"
    pd.DataFrame(table).to_csv(
        out / "strict_windows.csv", index=False, lineterminator="\n"
    )
    pd.DataFrame(matched).to_csv(
        out / "common_range.csv", index=False, lineterminator="\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", default="december")
    opts = parser.parse_args()
    measure(CACHE / "trials" / opts.name)
