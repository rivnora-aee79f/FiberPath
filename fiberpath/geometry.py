"""Simple fixed baselines with bounded local CT access. Input and output axes ZYX."""

import numpy as np
from scipy.ndimage import map_coordinates
from scipy.spatial import cKDTree


def unit(u):
    return u / np.maximum(np.linalg.norm(u, axis=-1, keepdims=True), 1.0e-9)


def direction(p, n=16):
    q = np.asarray(p, dtype=np.float32)[..., -n - 1 :, :]
    t = np.arange(q.shape[-2], dtype=np.float32) - (q.shape[-2] - 1) / 2
    d = (t[:, None] * q).sum(-2)
    return unit(d)


def frame(t):
    t = unit(t)
    a = np.eye(3, dtype=t.dtype)[np.argmin(abs(t), axis=-1)]
    u = unit(a - (a * t).sum(-1, keepdims=True) * t)
    return u, np.cross(t, u)


def path_length(p):
    p = np.array(p)
    return np.concatenate(
        [
            np.zeros(p.shape[:-2] + (1,)),
            np.cumsum(np.linalg.norm(np.diff(p, axis=-2), axis=-1), axis=-1),
        ],
        axis=-1,
    )


def pointwise(path, distances):
    v = path_length(path)
    return np.stack([np.interp(distances, v, s) for s in np.asarray(path).T], -1).astype(np.float32)


def straight(v, seeds, lead=128):
    t = direction(seeds)
    past = seeds[:, ::4]
    straightness = unit(np.diff(past, axis=1))
    residual = (1 - (straightness * t[:, None, :]).sum(-1)).mean(1)
    return seeds[:, None, -1] + np.arange(lead + 1, dtype=np.float32)[None, :, None] * t[
        :, None
    ], np.exp(-12 * residual)


def interp(v, p):
    return map_coordinates(
        v, np.moveaxis(p, -1, 0), order=1, output=np.float32, mode="nearest", prefilter=False
    )


def template(v, seeds, lead=128, hop=4):
    """Disc template tracker in a frame perpendicular to incoming direction.
    Cross sections are 15x15, candidate offsets +/- 3 in each direction.
    Fit normalized cross-correlation and apply a subpixel soft maximum."""
    n = len(seeds)
    out = np.empty((n, lead + 1, 3), np.float32)
    out[:, 0] = seeds[:, -1]
    t = direction(seeds)
    yy, xx = np.mgrid[-10:11, -10:11].astype(np.float32)
    kernel = np.exp(-(yy[3:-3, 3:-3] ** 2 + xx[3:-3, 3:-3] ** 2) / 36.0)
    kernel /= kernel.sum()
    rad = np.arange(-3, 4, dtype=np.float32)
    scores = []
    prev = out[:, 0]
    J = np.arange(hop, dtype=np.float32) + 1.0
    for h in range(0, lead, hop):
        u, w = frame(t)
        plane = yy[None, :, :, None] * u[:, None, None] + xx[None, :, :, None] * w[:, None, None]
        refcenter = prev - 1.5 * t
        ref = interp(v, refcenter[:, None, None] + plane[:, 3:-3, 3:-3])
        ref -= np.sum(ref * kernel, axis=(1, 2), keepdims=True)
        ref /= np.sqrt(np.sum(ref**2 * kernel, axis=(1, 2), keepdims=True) + 1)
        center = prev + hop * t
        cand = interp(v, center[:, None, None] + plane)
        patches = np.lib.stride_tricks.sliding_window_view(cand, (15, 15), axis=(1, 2))
        ac = np.einsum("nijxy,xy->nij", patches, kernel)
        vc = np.einsum("nijxy,nijxy,xy->nij", patches, patches, kernel) - ac**2
        corr = np.einsum("nijxy,nxy->nij", patches, ref * kernel) / np.sqrt(np.maximum(vc, 0) + 1)
        penalty = (rad[:, None] ** 2 + rad[None, :] ** 2) * 0.019
        cost = corr - penalty
        m = np.max(cost, axis=(1, 2))
        scores.append(m)
        weight = np.exp(24.0 * (cost - m[:, None, None]))
        weight /= weight.sum(axis=(1, 2), keepdims=True)
        shift = (
            np.sum(weight * rad[None, :, None], axis=(1, 2))[:, None] * u
            + np.sum(weight * rad[None, None, :], axis=(1, 2))[:, None] * w
        )
        step = unit(t + shift / hop)
        limit = min(lead - h, hop)
        out[:, h + 1 : h + 1 + limit] = prev[:, None] + J[None, :limit, None] * step[:, None]
        t = unit(0.57 * t + 0.43 * step)
        prev = out[:, h + limit]
    return out, np.quantile(scores, 0.2, axis=0)


def evaluate_path(track, truth):
    """The symmetric distance score is the worse direction's 95th percentile."""
    if len(track) != len(truth) or not np.all(np.isfinite(track)):
        return dict(endpoint=None, hd95=None, ok=0, ok3=0, ok5=0, mean=None)
    fwd = cKDTree(truth).query(track)[0]
    bwd = cKDTree(track).query(truth)[0]
    h = max(np.percentile(a, 95) for a in (fwd, bwd))
    end = float(np.linalg.norm(track[-1] - truth[-1]))
    return dict(
        endpoint=round(end, 5),
        hd95=round(float(h), 5),
        ok=int(h <= 4 and end <= 8),
        ok3=int(h <= 3 and end <= 8),
        ok5=int(h <= 5 and end <= 8),
        mean=round(float((fwd.mean() + bwd.mean()) / 2), 5),
    )
