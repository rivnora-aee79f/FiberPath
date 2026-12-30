"""Bilateral raw-CT continuation and symmetric per-bridge evidence."""

import numpy as np
from .candidates import align_features, cubic_points, make_tips, candidates
from .geometry import unit, direction, path_length
from .follow import extend, make_ct


def index_curve(curves, idx, t):
    u = np.clip(t, 0, curves.shape[1] - 1)
    a = u.astype(np.int32)
    b = np.minimum(a + 1, curves.shape[1] - 1)
    i = idx[:, None]
    return curves[i, a] + (curves[i, b] - curves[i, a]) * (u - a)[:, :, None]


def project_tips(tips, pairs, ct, models, lead=88, **kw):
    ids = np.unique(pairs)
    paths = np.zeros((len(tips.xyz), lead + 1, 3), np.float32)
    aux = np.zeros((len(tips.xyz), lead, 4), np.float32)
    if len(ids):
        src = np.ascontiguousarray(tips.history[ids, :, ::-1])
        p, z = extend(models, ct, src, lead=lead, **kw)
        paths[ids] = p[:, :, ::-1]
        aux[ids] = z
    return paths, aux


def distances(u, v):
    return np.linalg.norm(u - v, axis=-1)


def meet_features(t, pairs, pred, diag):
    f = align_features(t, pairs)
    i, j = pairs.T
    arc = f["gap"] * (1.0 + (1.0 - f["alignment"]) / 12)
    f["arc"] = arc
    ticks = np.linspace(0.0, 1.0, 17)[None, :] * arc[:, None]
    left = index_curve(pred, i, ticks)
    right = index_curve(pred, j, ticks)[:, ::-1]
    error = distances(left, right)
    f["miss_avg"] = error.mean(1)
    f["miss_max"] = error.max(1)
    f["miss_center"] = error[:, 6:11].mean(1)
    f["tip_better"] = np.minimum(error[:, 0], error[:, -1])
    f["tip_worse"] = np.maximum(error[:, 0], error[:, -1])
    d0 = unit(np.diff(left[:, ::4], axis=1))
    d1 = unit(np.diff(right[:, ::4], axis=1))
    cos = (d0 * d1).sum(-1)
    f["cos_avg"] = cos.mean(1)
    f["cos_min"] = cos.min(1)
    f["cos_end"] = np.minimum(cos[:, 0], cos[:, -1])
    s = np.arange(0.0, 13.0, 2.0)[None, :]
    pa = index_curve(pred, i, arc[:, None] + s)
    pb = index_curve(pred, j, arc[:, None] + s)
    la = distances(pa, t.history[j, -1:-14:-2])
    lb = distances(pb, t.history[i, -1:-14:-2])
    f["cross_best"] = np.minimum(la.mean(1), lb.mean(1))
    f["cross_worst"] = np.maximum(la.mean(1), lb.mean(1))
    f["cross_late"] = 0.5 * (la[:, -1] + lb[:, -1])
    da = index_curve(diag, i, ticks)
    db = index_curve(diag, j, ticks)[:, ::-1]
    f["spread"] = np.maximum(da[:, :, 1].mean(1), db[:, :, 1].mean(1))
    f["peak"] = np.maximum(da[:, :, 1].max(1), db[:, :, 1].max(1))
    f["bend"] = np.maximum(da[:, :, 3].max(1), db[:, :, 3].max(1))
    f["combined"] = error.mean(1) / (1.0 + np.sqrt(arc) * 0.15)
    d = direction(t.history, 8)
    cubic = cubic_points(t.xyz[i], t.xyz[j], d[i], d[j], np.linspace(0.0, 1.0, 17)[None, :])
    f["deviation"] = (distances(cubic, left) + distances(cubic, right)).mean(1) / 2.0
    return f


def bridge(t, pair, paths, arc, blend=0.6):
    """Matched tips and a continuous interior. Return both endpoints in XYZ order."""
    i, j = map(int, pair)
    n = max(3, int(np.ceil(arc)) + 1)
    s = np.linspace(0.0, 1.0, n)[None, :]
    idx = np.asarray([i])
    rev = np.asarray([j])
    a = index_curve(paths, idx, s * arc)
    b = index_curve(paths, rev, s * arc)[:, ::-1]
    h = (s * s * (3.0 - 2.0 * s))[..., None]
    consensus = (1 - h) * a + h * b
    d = direction(t.history[[i, j]], 8)
    cubic = cubic_points(t.xyz[idx], t.xyz[rev], d[:1], d[1:], s)
    final = (1 - blend) * cubic + blend * consensus
    final[0, 0] = t.xyz[i]
    final[0, -1] = t.xyz[j]
    return final[0]


def generate(traces, ct, models, rot=2, min_support=14.0, max_gap=72.0, **cfg):
    tips = make_tips(traces, min_length=min_support)
    pairs = candidates(tips, max_gap=max_gap)
    lead = 8 * int(np.ceil((max_gap * 1.032 + 12.0) / 8))
    paths, diag = project_tips(tips, pairs, ct, models, lead=lead, rot=rot, **cfg)
    feat = meet_features(tips, pairs, paths, diag)
    return tips, pairs, paths, diag, feat
