"""Make compact per-tile, equal-coverage, sensitivity and paired resampling tables.

The statistical unit is a CT block, not a link or a sliding window. These are
within-scroll sensitivity intervals. They cannot establish transfer to any
other scroll. The optional overlapping-edge merge is always reported.
"""

from __future__ import annotations
import argparse
import pandas as pd
import numpy as np
from .data import CACHE
from .experiment import read
from .retrieve import checksum

RANDOM = 20261230
N = 10000
EDGES = ["s3_01994_01494_00994_512", "s3_01994_01994_01494_512"]


def group_rows(df):
    df = df.copy()
    mask = df.group == "modern"
    df.loc[mask, "group"] = df.loc[mask, "tile"].str.split("_").str[0]
    return df


def save(out, name, data):
    if not isinstance(data, pd.DataFrame):
        data = pd.DataFrame(data)
    data.to_csv(out / (name + ".csv"), index=False, float_format="%.7g", lineterminator="\n")
    return data


def rate(n, d):
    return float(n) / d if d else np.nan


def continuations(df):
    rows = []
    for (group, lead), part in df.groupby(["group", "lead"], sort=True):
        ours = part[part.method == "fiberpath"].copy()
        keep = ours[ours.selected == 1][["tile", "id"]]
        assert len(ours) == len(ours.drop_duplicates(["tile", "id"]))
        for method, all_cases in part.groupby("method"):
            assert len(all_cases) == len(ours)
            if method == "fiberpath":
                top = all_cases[all_cases.selected == 1]
            else:
                top = all_cases.sort_values(
                    ["confidence", "tile", "id"], ascending=[False, True, True]
                ).iloc[: len(keep)]
            same = all_cases.merge(keep, on=["tile", "id"], validate="one_to_one")
            for label, sub in [("all", all_cases), ("same_seeds", same), ("matched_count", top)]:
                rows.append(
                    dict(
                        group=group,
                        lead=lead,
                        method=method,
                        subset=label,
                        n=len(sub),
                        total=len(all_cases),
                        ok=sub.ok.sum(),
                        ok3=sub.ok3.sum(),
                        ok5=sub.ok5.sum(),
                        rate=rate(sub.ok.sum(), len(sub)),
                        coverage=rate(len(sub), len(all_cases)),
                        endpoint=sub.endpoint.median(),
                        hd95=sub.hd95.median(),
                        leaving_crop=(sub.inside == 0).sum(),
                        deployable_pass=((sub.ok == 1) & (sub.inside == 1)).sum(),
                    )
                )
    return pd.DataFrame(rows)


def comparator(single, df):
    key = ["group", "tile", "id", "lead"]
    subset = single[single.method == "single_default"][key]
    same = df.merge(subset, on=key, validate="many_to_one")
    assert len(same) == 3 * len(subset)
    same["complete"] = 1
    joined = pd.concat([single, same], ignore_index=True)
    rows = []
    for (group, lead), block in joined.groupby(["group", "lead"]):
        ref = block[block.method == "single_default"]
        done = ref[ref.complete == 1][["tile", "id"]]
        for method, d in block.groupby("method"):
            assert len(d) == len(ref)
            complete = d[d.complete == 1]
            joint = d.merge(done, on=["tile", "id"], validate="one_to_one")
            rows.append(
                dict(
                    group=group,
                    lead=lead,
                    method=method,
                    n=len(d),
                    complete=len(complete),
                    ok=d.ok.sum(),
                    all_rate=rate(d.ok.sum(), len(d)),
                    on_complete=rate(complete.ok.sum(), len(complete)),
                    default_completed=len(joint),
                    ok_on_default=joint.ok.sum(),
                    on_default=rate(joint.ok.sum(), len(joint)),
                    hd95_on_complete=complete.hd95.median(),
                )
            )
    return pd.DataFrame(rows), joined


def split_gaps(df):
    return {
        "all": df,
        "interior": df[df.edge >= 40],
        "boundary": df[df.edge < 40],
        "over20": df[df.length >= 20],
        "over40": df[df.length >= 40],
        "over60": df[df.length >= 60],
        "new": df[df.inherited == 0],
        "interior20": df[(df.edge >= 40) & (df.length >= 20)],
    }


def bridges(df, by_tile=False):
    rows = []
    keys = ["group", "tile", "method", "radius"] if by_tile else ["group", "method", "radius"]
    for labels, block in df.groupby(keys, sort=True):
        for label, d in split_gaps(block).items():
            kind = d.kind.value_counts()
            same = int(kind.get("same", 0))
            bad = int(kind.get("different", 0))
            unk = int(kind.get("unknown", 0))
            ok = d[d.supported == 1]
            assert same + bad + unk == len(d) and len(ok) <= same
            rows.append(
                dict(
                    **dict(zip(keys, labels)),
                    subset=label,
                    exported=len(d),
                    matched=same + bad,
                    same=same,
                    different=bad,
                    unknown=unk,
                    ordered=d.ordered.sum(),
                    supported=len(ok),
                    same_but_failed=same - len(ok),
                    support_per_export=rate(len(ok), len(d)),
                    different_per_matched=rate(bad, same + bad),
                    unresolved=rate(unk, len(d)),
                    supported_arc=ok.span.sum(),
                    median_gap=ok.length.median(),
                    max_gap=ok.length.max(),
                )
            )
    return pd.DataFrame(rows)


def paired(df, experiment, value, compares, cluster=False, metric="count"):
    """Sample a common tile index for both methods in every draw."""
    rows = []
    for group, block in df.groupby("group"):
        if group.startswith("PHerc"):
            continue
        block = block.copy()
        if cluster:
            if not all(t in set(block.tile) for t in EDGES):
                continue
            block.loc[block.tile.isin(EDGES), "tile"] = "shared_edge"
        keys = sorted(set(block.tile))
        if not keys:
            continue
        ix = np.random.default_rng(RANDOM).integers(len(keys), size=(N, len(keys)))

        def get(method):
            z = block[block.method == method]
            f = z.groupby("tile")[value].agg(["sum", "size"]).reindex(keys, fill_value=0)
            y = f["sum"].to_numpy(dtype=float)
            bases = f["size"].to_numpy(dtype=float)
            calls = y[ix].sum(1)
            if metric == "rate":
                if not bases.sum():
                    return None
                sizes = bases[ix].sum(1)
                return (
                    y.sum() / bases.sum(),
                    np.divide(calls, sizes, out=np.full(N, np.nan), where=sizes != 0),
                    y,
                    bases,
                )
            return y.sum(), calls, y, bases

        for ours, other in compares:
            a = get(ours)
            b = get(other)
            if a is None or b is None:
                continue
            y1, r1, w1, n1 = a
            y0, r0, w0, n0 = b
            lo, hi = np.nanquantile(r1 - r0, [0.025, 0.975])
            if metric == "rate":
                assert np.array_equal(n1, n0)
            drops = w1 - w0
            rows.append(
                dict(
                    group=group,
                    task=experiment,
                    metric=metric,
                    blocks=len(keys),
                    merge_edge=int(cluster),
                    method=ours,
                    reference=other,
                    estimate=y1,
                    base=y0,
                    difference=y1 - y0,
                    low=lo,
                    high=hi,
                    more=int((drops > 0).sum()),
                    same=int((drops == 0).sum()),
                    less=int((drops < 0).sum()),
                )
            )
    return rows


def summarize(d):
    folder = d / "scores"
    out = d / "tables"
    out.mkdir(parents=True, exist_ok=True)
    for k, h in read(folder / "results.json").items():
        if checksum(folder / k) != h:
            raise ValueError("Unrecognized score table " + k)

    def load(name):
        return group_rows(pd.read_csv(folder / (name + ".csv")))

    trajectories = load("trajectories")
    g = load("gaps")
    w = load("windows")
    save(out, "continuation", continuations(trajectories))
    save(
        out,
        "by_tile",
        trajectories.groupby(["group", "tile", "lead", "method"])
        .agg(
            n=("ok", "size"),
            ok=("ok", "sum"),
            rate=("ok", "mean"),
            median_hd95=("hd95", "median"),
            median_endpoint=("endpoint", "median"),
        )
        .reset_index(),
    )
    save(out, "bridges", bridges(g))
    gap = g[g.radius == 4].copy()
    save(out, "bridges_by_tile", bridges(gap, True))
    for keys, name in [
        (["group", "span", "method"], "coverage"),
        (["group", "tile", "span", "method"], "coverage_by_tile"),
    ]:
        save(
            out,
            name,
            w.groupby(keys)
            .agg(n=("ok", "size"), ok=("ok", "sum"), rate=("ok", "mean"))
            .reset_index(),
        )
    extra = None
    if (folder / "single.csv").is_file():
        result, extra = comparator(load("single"), trajectories)
        save(out, "neural_subset", result)
    outrows = []
    pairs = [("balanced", m) for m in ["chains", "base", "pr3170", "tangent", "bilateral"]] + [
        (m, "pr3170") for m in ("precise", "explore", "bilateral")
    ]
    gap["identity_disagreement"] = (gap.kind == "different").astype(int)
    gap["unknown"] = (gap.kind == "unknown").astype(int)
    for merge in [False, True]:
        for h in [64, 128]:
            sub = trajectories[trajectories.lead == h]
            outrows += paired(
                sub,
                "continuation_" + str(h),
                "ok",
                [("fiberpath", "template"), ("fiberpath", "straight")],
                merge,
                "rate",
            )
            if extra is not None:
                outrows += paired(
                    extra[extra.lead == h],
                    "single_" + str(h),
                    "ok",
                    [("fiberpath", "single_default"), ("fiberpath", "single_relaxed")],
                    merge,
                    "rate",
                )
        for h in (128, 256):
            outrows += paired(w[w.span == h], "coverage_" + str(h), "ok", pairs, merge, "rate")
        for field in ["supported", "identity_disagreement", "unknown"]:
            outrows += paired(gap, "all_" + field, field, pairs, merge)
        for name, part in split_gaps(gap).items():
            if name in ("interior", "over20", "over40", "new", "interior20"):
                outrows += paired(part, name + "_supported", "supported", pairs, merge)
    save(out, "paired_intervals", outrows)
    print("Reports written to", out.name)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--name", default="december")
    args = p.parse_args()
    summarize(CACHE / "trials" / args.name)
