"""Reconcile two raw-CT predictions, build a forest of disjoint non-branching chains.
All arrays here use XYZ voxel coordinates. No path is linked to itself.
"""

from dataclasses import dataclass
from collections import Counter, defaultdict
from scipy.spatial import cKDTree
import numpy as np
from .geometry import pointwise, path_length
from .meet import bridge


@dataclass(frozen=True)
class Policy:
    mode: str = "bilateral"
    ceiling: float = 4.2
    margin: float = 0.9
    support: float = 14.0
    max_gap: float = 72.0
    min_forward: float = 0.54
    min_alignment: float = 0.708
    obstacle: float = 2.0
    blend: float = 0.6
    min_room: float = 0.0
    max_peak: float = 1.0e6
    limit_turn: float = 1.0e6


def cost(f, mode="bilateral"):
    if mode == "geometry":
        return 0.7 * f["mean_offset"] + 0.3 * f["worst_offset"]
    if mode == "distance":
        return f["gap"]
    if mode == "follow":
        return 0.4 * f["miss_avg"] + 0.2 * f["tip_worse"] + 0.4 * f["cross_late"]
    if mode == "bilateral":
        return cost(f, "follow") + 0.025 * f["gap"] + 0.2 * f["mean_offset"]
    if mode == "crosscheck":
        # At a crossing, two extrapolations can meet by accident. Ask them
        # to follow a further 12 voxels of the actual opposing arm too.
        uncertain = 0.80 * np.maximum(0.0, np.sqrt(f["peak"]) - 2.7)
        offset = 0.15 * f["mean_offset"] / (1.0 + 0.07 * f["gap"])
        return (
            0.38 * f["miss_avg"]
            + 0.15 * f["tip_worse"]
            + 0.27 * f["cross_late"]
            + 0.20 * f["cross_worst"]
            + uncertain
            + offset
            + 0.006 * f["gap"]
        )
    if mode == "late":
        return (
            0.7 * f["cross_late"]
            + 0.3 * f["miss_center"]
            + 0.022 * f["gap"]
            + 0.10 * f["mean_offset"]
        )
    if mode == "reliable":
        return (
            cost(f, "late") + 0.18 * np.maximum(0, np.sqrt(f["peak"]) - 2.5) + 0.16 * f["tip_worse"]
        )
    if mode == "adaptive":
        # Raw projected disagreement grows with span. Keep the cost of an
        # uncertain crossing high even when both initial headings line up.
        uncertainty = 0.58 * np.maximum(0.0, np.sqrt(f["peak"]) - 2.9)
        shape = 0.18 * f["mean_offset"] / (1.0 + 0.05 * f["gap"])
        return (
            0.24 * f["miss_avg"]
            + 0.16 * f["tip_worse"]
            + 0.60 * f["cross_late"]
            + shape
            + uncertainty
            + 0.010 * f["gap"]
        )
    if mode == "span":
        penalty = 0.4 * np.maximum(0.0, np.sqrt(f["peak"]) - 3.0)
        return (
            0.26 * f["miss_avg"]
            + 0.12 * f["tip_worse"]
            + 0.22 * f["cross_worst"]
            + 0.4 * f["cross_late"]
            + penalty
            + 0.14 * f["mean_offset"] / (1.0 + 0.04 * f["gap"])
            + 0.008 * f["gap"]
        )
    raise ValueError(mode)


def mutual(pairs, values, n):
    """True only if each end picks the other. Ties give zero margin."""
    if values.shape != (len(pairs),) or not np.all(np.isfinite(values)):
        raise ValueError("Invalid costs")
    a, b = pairs.T
    best = np.full(n, np.inf)
    np.minimum.at(best, a, values)
    np.minimum.at(best, b, values)
    hits = np.zeros(n, np.int64)
    np.add.at(hits, a, values == best[a])
    np.add.at(hits, b, values == best[b])
    alt = np.full(n, np.inf)
    np.minimum.at(alt, a, np.where(values == best[a], np.inf, values))
    np.minimum.at(alt, b, np.where(values == best[b], np.inf, values))
    alt[hits > 1] = best[hits > 1]
    return (best[a] == values) & (best[b] == values) & (hits[a] == 1) & (hits[b] == 1), np.minimum(
        alt[a], alt[b]
    ) - values


def allowed(tips, pairs, f, policy, custom=None):
    score = cost(f, policy.mode) if custom is None else np.asarray(custom)
    agree, advantage = mutual(pairs, score, len(tips.side))
    masks = {
        "ambiguous": (~agree) | (advantage < policy.margin),
        "distance": f["gap"] > policy.max_gap,
        "too_short": f["short_support"] < policy.support,
        "heading": (f["forward"] < policy.min_forward) | (f["alignment"] < policy.min_alignment),
        "uncertain": (f["peak"] > policy.max_peak) | (f["bend"] > policy.limit_turn),
        "cost": score > policy.ceiling,
    }
    reason = np.full(len(score), "", dtype="<U20")
    for k, m in masks.items():
        reason[m & (reason == "")] = k
    which = np.flatnonzero(reason == "")
    return which[np.argsort(score[which], kind="stable")], reason, score, advantage


class Barrier:
    """Avoid crossing measured support from the same family; include links accepted earlier."""

    def __init__(self, traces, distance):
        self.distance = distance
        self.trees = {}
        self.occupied = defaultdict(list)
        self.extras = {}
        data = defaultdict(list)
        for t in traces:
            p = np.asarray(t["points"])
            length = path_length(p)[-1]
            v = pointwise(p, np.linspace(0, length, int(np.ceil(length)) + 1))
            data[int(t.get("family", -1))].append(v)
        for f, v in data.items():
            self.trees[f] = cKDTree(np.concatenate(v))

    @staticmethod
    def inner(p):
        return p[(np.linalg.norm(p - p[0], axis=1) > 3) & (np.linalg.norm(p - p[-1], axis=1) > 3)]

    def blocked(self, p, f):
        x = self.inner(p)
        if not len(x):
            return False

        def hit(tree):
            return np.any(tree.query(x, distance_upper_bound=self.distance)[0] < self.distance)

        for k, tree in self.trees.items():
            if k != f and k != -1 and f != -1:
                continue
            if hit(tree):
                return True
            if k in self.extras and hit(self.extras[k]):
                return True
            for pts in self.occupied[k]:
                if np.any(((x[:, None] - pts[None]) ** 2).sum(-1) < self.distance**2):
                    return True
        return False

    def enter(self, p, f):
        v = self.inner(p)
        if not len(v):
            return
        self.occupied[f].append(v)
        if len(self.occupied[f]) >= 24:
            group = self.occupied[f]
            if f in self.extras:
                group.append(self.extras[f].data)
            self.extras[f] = cKDTree(np.concatenate(group))
            self.occupied[f] = []


class Components:
    def __init__(self, n):
        self.parent = np.arange(n)

    def root(self, i):
        while i != self.parent[i]:
            self.parent[i] = self.parent[self.parent[i]]
            i = self.parent[i]
        return int(i)

    def combine(self, i, j):
        a = self.root(i)
        b = self.root(j)
        if a == b:
            raise ValueError("cycle")
        self.parent[b] = a


def reconcile(traces, tips, pairs, pred, feat, shape_xyz, policy=Policy(), custom=None, gate=None):
    """Return a complete map of accepted and refused candidates, in input order."""
    ids, reason, score, advantage = allowed(tips, pairs, feat, policy, custom)
    comp = Components(len(traces))
    links = []
    consumed = set()
    # An unclassified fragment is allowed to link to a classified one, but
    # it must never become a conduit between opposite known families.
    known = np.array([int(t.get("family", -1)) for t in traces], dtype=np.int32)
    shape = np.array(shape_xyz)
    fence = Barrier(traces, policy.obstacle) if policy.obstacle > 0 else None
    for ix in ids:
        i, j = map(int, pairs[ix])
        a, b = map(int, tips.owner[[i, j]])
        if i in consumed or j in consumed:
            raise AssertionError("Not one-to-one")
        if comp.root(a) == comp.root(b):
            reason[ix] = "cycle"
            continue
        families = {int(known[comp.root(o)]) for o in (a, b)} - {-1}
        if len(families) > 1:
            reason[ix] = "family"
            continue
        if gate is not None and not gate(ix):
            reason[ix] = "gate"
            continue
        path = bridge(tips, (i, j), pred, feat["arc"][ix], blend=policy.blend)
        if not np.isfinite(path).all():
            raise ArithmeticError("nonfinite proposal")
        if (path < policy.min_room).any() or (path > shape - 1 - policy.min_room).any():
            reason[ix] = "boundary"
            continue
        family = next(iter(families), -1)
        if fence is not None:
            if fence.blocked(path, family):
                reason[ix] = "obstructed"
                continue
            fence.enter(path, family)
        comp.combine(a, b)
        consumed.update((i, j))
        known[comp.root(a)] = family
        links.append((int(ix), (a, int(tips.side[i])), (b, int(tips.side[j])), path))
        reason[ix] = "link"
    assert not np.any(reason == "")
    return links, dict(reason=reason, cost=score, margin=advantage)


def assemble(traces, links):
    """Join paths without replacing any measured point or interchanging XYZ and ZYX."""
    connection = {}
    for link, left, right, path in links:
        if left in connection or right in connection:
            raise ValueError("Reused endpoint")
        connection[left] = (right, np.asarray(path), link)
        connection[right] = (left, np.asarray(path)[::-1], link)
    out = []
    seen = set()
    for start in range(len(traces)):
        if start in seen:
            continue
        ends = [s for s in (0, 1) if (start, s) not in connection]
        if not ends:
            continue
        node, side = start, ends[0]
        parts = []
        gaps = []
        length = 0
        source = []
        ids = []
        families = set()
        while True:
            if node in seen:
                raise ValueError("Link cycle")
            seen.add(node)
            source.append((node, side))
            tr = traces[node]
            p = np.asarray(tr["points"])
            families.add(int(tr.get("family", -1)))
            if side:
                p = p[::-1]
            if length and not np.allclose(p[0], parts[-1][-1], atol=0.001, rtol=0):
                raise ValueError("End mismatch")
            for u, v in tr.get("gaps", []):
                if side:
                    u, v = len(p) - 1 - v, len(p) - 1 - u
                base = length - 1 if length else 0
                gaps.append([int(u + base), int(v + base)])
            parts.append(p[1:] if length else p)
            length += len(parts[-1])
            if (node, 1 - side) not in connection:
                break
            (node, side), edge, idx = connection[(node, 1 - side)]
            if not np.allclose(p[-1], edge[0], atol=0.001, rtol=0):
                raise ValueError("Start mismatch")
            gaps.append([length - 1, length - 2 + len(edge)])
            parts.append(edge[1:])
            length += len(parts[-1])
            ids.append(int(idx))
        families.discard(-1)
        if len(families) > 1:
            raise ValueError("Inconsistent fiber families")
        out.append(
            dict(
                points=np.concatenate(parts, axis=0),
                gaps=sorted(gaps),
                family=next(iter(families), -1),
                fragments=source,
                link_indices=ids,
            )
        )
    if len(seen) != len(traces) or len(out) + len(links) != len(traces):
        raise ValueError("Invalid component topology")
    return out
