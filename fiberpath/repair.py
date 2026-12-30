"""Raw-CT verification of candidate fragment links, independent of any particular detector."""

from dataclasses import replace
import numpy as np
from .candidates import make_tips, candidates, align_features
from .meet import meet_features
from .follow import extend
from .join import reconcile, assemble, Policy


def trace_budget(tips, pairs, ct, models, rot=2, **cfg):
    """Spend the forward passes only on the arclength needed for each endpoint."""
    feat = align_features(tips, pairs)
    arc = feat["gap"] * (1.0 + (1.0 - feat["alignment"]) / 12)
    budget = (np.ceil((arc + 12) / 16) * 16).astype(int)
    limit = np.zeros(len(tips.xyz), dtype=np.int32)
    for side in pairs.T:
        np.maximum.at(limit, side, budget)
    most = int(limit.max(initial=0))
    paths = np.zeros((len(limit), most + 1, 3), np.float32)
    diag = np.zeros((len(limit), most, 4), np.float32)
    for l in np.unique(limit[limit > 0]):
        which = np.flatnonzero(limit == l)
        src = np.ascontiguousarray(tips.history[which, :, ::-1])
        p, d = extend(models, ct, src, lead=int(l), rot=rot, **cfg)
        paths[which, : l + 1] = p[:, :, ::-1]
        diag[which, :l] = d
    return paths, diag, limit


def prepare(traces, ct, models, min_support=14.0, max_gap=72.0, bound=None, rot=2, **cfg):
    """Optional bound is admissible only for the bilateral formula, including the ambiguity margin."""
    tips = make_tips(traces, min_length=min_support)
    pairs = candidates(tips, max_gap=max_gap)
    if bound is not None:
        f = align_features(tips, pairs)
        pairs = pairs[0.025 * f["gap"] + 0.2 * f["mean_offset"] <= bound + 1.0e-5]
    if not len(pairs):
        empty = np.zeros((len(tips.xyz), 1, 3), np.float32)
        return tips, pairs, empty, {}, np.zeros(len(tips.xyz), np.int32)
    paths, diag, limit = trace_budget(tips, pairs, ct, models, rot=rot, **cfg)
    features = meet_features(tips, pairs, paths, diag)
    return tips, pairs, paths, features, limit


def process(traces, ct, models, policy, rot=2, **cfg):
    """Return new polylines plus an audit trail. Input traces remain unmodified."""
    bound = policy.ceiling + policy.margin if policy.mode == "bilateral" else None
    tips, pairs, pred, features, budget = prepare(
        traces,
        ct,
        models,
        min_support=policy.support,
        max_gap=policy.max_gap,
        bound=bound,
        rot=rot,
        **cfg,
    )
    if len(pairs):
        links, audit = reconcile(
            traces, tips, pairs, pred, features, np.array(ct.shape[-3:][::-1]), policy
        )
    else:
        links = []
        audit = dict(reason=np.array([], dtype=str), cost=np.empty(0), margin=np.empty(0))
    result = assemble(traces, links)
    return result, dict(
        links=links, tips=tips, pairs=pairs, features=features, budget=budget, **audit
    )
