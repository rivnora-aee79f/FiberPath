"""Score already sealed trajectories. A missing identity is never a correct link."""

import csv
from collections import defaultdict
from pathlib import Path
from time import monotonic
import numpy as np
from scipy.spatial import cKDTree
from .data import annotations, tracks, cumulative, resample, volume
from .geometry import evaluate_path
from .follow import certainty
from .link_truth import AnchorIndex
from .margins import gap_stats
from .profiles import PROFILES, REJECT_ABOVE
from .reference_links import detail, unpack
from .transfer import EXAMPLES
from .retrieve import checksum
from .experiment import read, write, verify, cases, BASELINES


def table(path, rows):
    if not rows:
        return
    path.parent.mkdir(exist_ok=True, parents=True)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, keys, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def hidden(t, key):
    if t is None:
        file = EXAMPLES / "withheld" / (key + ".npy")
        if checksum(file) != read(EXAMPLES / "manifest.json")[key]["reference"]:
            raise ValueError("Changed external reference")
        return {0: np.load(file, allow_pickle=False)}
    return {k: p[32:] for k, p in tracks(t) if len(p) >= 97}


def score_tracks(d, group, key, t, ids, seeds):
    y = hidden(t, key)
    if list(map(int, ids)) != list(y):
        raise ValueError("Mismatched case IDs")
    rows = []
    for method in ("straight", "template", "fiberpath"):
        role = "follow" if method == "fiberpath" else "simple"
        pred = d / "predictions" / role / key / (method + ".npz")
        with np.load(pred, allow_pickle=False) as data:
            if not np.array_equal(data["ids"], ids):
                raise ValueError("Missing trials")
            paths = data["paths"]
            if not np.allclose(paths[:, 0], seeds[:, -1], rtol=0, atol=0.001):
                raise ValueError("Seed mismatch")
            for h, c in REJECT_ABOVE.items():
                if t is None and h > 64:
                    continue
                conf = certainty(data["aux"][:, :h]) if role == "follow" else data["confidence"]
                for j, i in enumerate(ids):
                    truth = y[int(i)]
                    if len(truth) < h + 1:
                        continue
                    if not np.allclose(truth[0], seeds[j, -1], rtol=0, atol=0.001):
                        raise ValueError("Target not continuous")
                    est = paths[j, : h + 1]
                    result = evaluate_path(est, truth[: h + 1])
                    # Primary scores are geometric. A separate flag discloses
                    # whether any prediction used border padding past the ROI.
                    shape = (
                        np.array([t.size] * 3)
                        if t is not None
                        else np.array(
                            np.load(
                                EXAMPLES / key / "ct.npy", mmap_mode="r", allow_pickle=False
                            ).shape
                        )
                    )
                    inside = int(
                        np.isfinite(est).all() and (est >= 0).all() and (est <= shape - 1).all()
                    )
                    rows.append(
                        dict(
                            group=group,
                            tile=key,
                            method=method,
                            id=int(i),
                            lead=h,
                            inside=inside,
                            confidence=round(float(conf[j]), 7),
                            selected=int(conf[j] >= -c) if method == "fiberpath" else None,
                            **result,
                        )
                    )
    return rows


def gap_key(t, gap):
    """Order-independent endpoint ID to separate inherited and proposed gaps."""
    i, j = gap
    a = sorted(tuple(np.asarray(t["points"][k], float).round(3)) for k in (i, j))
    return tuple(a)


def score_gaps(idx, out, size, inherited, rad):
    for row in gap_stats(idx, out, size, radius=rad):
        trace = out[row["trace"]]
        ab = trace["gaps"][row["bridge"]]
        row["inherited"] = int(gap_key(trace, ab) in inherited)
        row["x"], row["y"], row["z"] = row.pop("midpoint")
        yield row


def window_test(idx, out, lengths=(128, 256), stride=32):
    """Does one exported fiber recover the annotated interval in either direction?

    The two endpoints must both be within eight cells of the same prediction.
    Use the nearest location to each end on that prediction, in either order.
    Compare the whole intervening arc in both directions. Count each fixed
    ground-truth window once, even if more than one curve covers it.
    """
    lines = [resample(np.asarray(t["points"])[:, ::-1]) for t in out]
    if lines:
        flat = np.concatenate(lines)
        owner = np.repeat(np.arange(len(lines)), list(map(len, lines)))
        base = np.r_[0, np.cumsum(list(map(len, lines)))]
        tree = cKDTree(flat)

    def nearby(q):
        if not lines:
            return {}
        hit = tree.query_ball_point(q, 8.0)
        if not hit:
            return {}
        k = np.array(hit)
        err = np.linalg.norm(flat[k] - q, axis=1)
        order = k[np.lexsort((k, err))]
        found = {}
        for i in order:
            found.setdefault(int(owner[i]), int(i - base[owner[i]]))
        return found

    for k, v in idx.traces.items():
        if len(v) < min(lengths) + 1:
            continue
        cache = {}
        for size in lengths:
            for start in range(0, len(v) - size, stride):
                end = start + size
                if start not in cache:
                    cache[start] = nearby(v[start])
                if end not in cache:
                    cache[end] = nearby(v[end])
                a = cache[start]
                b = cache[end]
                g = v[start : end + 1]
                ok = 0
                for o in sorted(a.keys() & b.keys()):
                    i, j = a[o], b[o]
                    if abs(j - i) < 0.8 * size or abs(j - i) > 1.2 * size:
                        continue
                    p = lines[o][min(i, j) : max(i, j) + 1]
                    if i > j:
                        p = p[::-1]
                    # No identical-length assumption here.
                    if (
                        np.percentile(cKDTree(g).query(p)[0], 95) <= 4
                        and np.percentile(cKDTree(p).query(g)[0], 95) <= 4
                    ):
                        ok = 1
                        break
                yield dict(id=k, start=start, span=size, ok=ok)


def evaluate(d):
    groups = verify(d)
    folder = d / "scores"
    folder.mkdir(exist_ok=True, parents=True)
    seedrows = []
    coverage = []
    totals = []
    begin = monotonic()
    for group, key, t, v, ids, seeds in cases(d, groups):
        stamp = dict(group=group, tile=key)
        seedrows.extend(score_tracks(d, group, key, t, ids, seeds))
        if t is None:
            continue
        valid, stats = annotations(t)
        coverage.append(
            dict(
                **stamp,
                **stats,
                eligible64=len(ids),
                eligible128=sum(cumulative(p)[-1] >= 160 for p in valid.values()),
            )
        )
        source = d / "predictions" / "links" / key
        # The input chains are pinned at inference. Verify before using them to
        # flag inherited links. They do not affect the main headline counts.
        before = d.parents[1] / "zones" / key / "chains.npz"
        if checksum(before) != read(source / "done.json")["controls"]["input"]:
            raise ValueError("Initial chains changed")
        inherited = {gap_key(t0, g) for t0 in unpack(before) for g in t0.get("gaps", [])}
        idx = AnchorIndex(t)
        for method in (*BASELINES, *PROFILES):
            dest = folder / "per_tile" / key / method
            if (dest / "complete.json").is_file():
                totals.append(read(dest / "complete.json"))
                continue
            out = unpack(source / (method + ".npz"))
            counts = dict(**stamp, method=method, **detail(out))
            per = []
            for rad in (4, 3, 5):
                for row in score_gaps(idx, out, t.size, inherited, rad):
                    per.append(dict(**stamp, method=method, radius=rad, **row))
            table(dest / "gaps.csv", per)
            table(
                dest / "windows.csv",
                [dict(**stamp, method=method, **x) for x in window_test(idx, out)],
            )
            totals.append(counts)
            write(dest / "complete.json", counts)
        print(group, key, "scored", round(monotonic() - begin, 1), "s", flush=True)
    table(folder / "trajectories.csv", seedrows)
    table(folder / "eligibility.csv", coverage)
    table(folder / "chains.csv", totals)
    for fname in ("gaps", "windows"):
        target = folder / (fname + ".csv")
        with target.open("wb") as f:
            header = None
            for part in sorted((folder / "per_tile").glob("*/*/" + fname + ".csv")):
                with part.open("rb") as src:
                    first = src.readline()
                    if header is None:
                        header = first
                        f.write(header)
                    if first != header:
                        raise ValueError("Inconsistent table schema")
                    f.write(src.read())
    write(folder / "results.json", {p.name: checksum(p) for p in sorted(folder.glob("*.csv"))})
    print("Scored outputs", folder.name, "after", round(monotonic() - begin, 1), "s", flush=True)
