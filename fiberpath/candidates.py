"""Pair fragment ends in XYZ. One vertex per free tip. No ground-truth access."""

from dataclasses import dataclass
import numpy as np
from scipy.spatial import cKDTree
from .geometry import unit, direction, pointwise, path_length


@dataclass
class Tips:
    owner: np.ndarray
    side: np.ndarray
    family: np.ndarray
    history: np.ndarray
    length: np.ndarray
    support: np.ndarray

    @property
    def xyz(self):
        return self.history[:, -1]


def make_tips(traces, min_length=14.0):
    """Use only measured points back to the previous bridge. Short histories are padded at the far end."""
    rows = []
    for i, tr in enumerate(traces):
        p = np.asarray(tr["points"], np.float64)
        if p.ndim != 2 or p.shape[1] != 3 or len(p) < 2 or not np.isfinite(p).all():
            raise ValueError("Expected finite XYZ polyline")
        gaps = sorted(tr.get("gaps", []))
        L = path_length(p)[-1]
        if L < min_length:
            continue
        for side in [0, 1]:
            if side == 0:
                q = p[: gaps[0][0] + 1] if gaps else p
            else:
                q = (p[gaps[-1][1] :] if gaps else p)[::-1]
            if len(q) < 2:
                continue
            support = path_length(q)[-1]
            if support < min_length:
                continue
            h = pointwise(q, np.arange(32, -1, -1))
            missing = np.arange(32, -1, -1) > support
            if missing.any():
                # Constant terminal tangent at the far end. No extrapolation ahead of the tip.
                back = unit(q[-1] - pointwise(q, [max(0.0, support - 5.0)])[0])
                h[missing, :] = q[-1] + (np.arange(32, -1, -1)[missing] - support)[:, None] * back
            rows.append((i, side, int(tr.get("family", -1)), h, L, support))
    if not rows:
        ix = np.empty(0, np.int32)
        z = np.empty((0, 33, 3), np.float32)
        return Tips(ix, ix, ix, z, ix.astype(float), ix.astype(float))
    return Tips(*(np.asarray(a) for a in zip(*rows)))


def candidates(tips, max_gap=72.0, min_gap=1.75, align=0.63, forward=0.30):
    """Generate a symmetric, unordered candidate set. No hidden matches."""
    if max_gap <= min_gap or min_gap < 0:
        raise ValueError("Require max_gap > min_gap >= 0")
    v = tips.xyz
    t = direction(tips.history, n=8)
    pairs = cKDTree(v).query_pairs(max_gap, output_type="ndarray")
    i, j = pairs.T
    ok = (tips.owner[i] != tips.owner[j]) & (
        (tips.family[i] == tips.family[j]) | (tips.family[i] < 0) | (tips.family[j] < 0)
    )
    w = v[j] - v[i]
    delta = np.linalg.norm(w, axis=-1)
    u = unit(w)
    ok &= (delta >= min_gap) & ((t[i] * t[j]).sum(1) < -align)
    front = np.minimum((t[i] * u).sum(1), (-t[j] * u).sum(1))
    ok &= front > np.where(delta < 6, 0.05, forward)
    p = pairs[ok]
    if len(p):
        p = p[np.lexsort((p[:, 1], p[:, 0]))]
    return p


def align_features(tips, pairs):
    i, j = pairs.T
    p = tips.xyz
    d = direction(tips.history, 8)
    w = p[j] - p[i]
    gap = np.linalg.norm(w, axis=1)
    u = unit(w)
    a = (u * d[i]).sum(1)
    b = -(u * d[j]).sum(1)
    op = -(d[i] * d[j]).sum(1)
    lean = gap * np.linalg.norm(unit(d[i] - d[j]) - u, axis=1)
    dy = gap * np.sqrt(np.maximum(0.0, 1.0 - np.minimum(a, b) ** 2))
    return dict(
        gap=gap,
        alignment=op,
        forward=np.minimum(a, b),
        sides=(a + b) / 2,
        mean_offset=lean,
        worst_offset=dy,
        shorter=np.minimum(tips.length[i], tips.length[j]),
        short_support=np.minimum(tips.support[i], tips.support[j]),
        longer=np.maximum(tips.length[i], tips.length[j]),
    )


def cubic_points(left, right, a, b, f, gain=1.0):
    """Blend tip tangents with a cubic Hermite segment. f has one column per required sample."""
    s = np.linalg.norm(right - left, axis=-1)[:, None, None] * gain
    u = np.asarray(f)[..., None]
    return (
        left[:, None]
        + (right - left)[:, None] * (3 * u * u - 2 * u**3)
        + s * (a[:, None] * u * (1 - u) ** 2 + b[:, None] * u * u * (1 - u))
    )
