"""Inference is independent from training labels. Arrays use local Z, Y, X in voxels."""

import math
from pathlib import Path
import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import load_file
from .net import Follower, decision_batch, make_ct, norm, FUTURE


def restore(path, device="cpu"):
    with safe_open(str(path), framework="pt", device="cpu") as f:
        meta = f.metadata()
    model = Follower(int(meta["width"]))
    model.load_state_dict(load_file(str(path), device="cpu"), strict=True)
    model = model.to(device).eval()
    if device == "cuda" or str(device).startswith("cuda"):
        model = model.to(memory_format=torch.channels_last)
    return model


def setup(device):
    torch.set_num_threads(4)
    if str(device).startswith("cuda"):
        torch.cuda.set_per_process_memory_fraction(0.35)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True


def extend_tensor(
    models, v, seed, lead=128, hop=8, ahead=8, rot=4, seed_len=16, scale=1.0, gain=1.0, sign=1
):
    if not (lead >= 1 and 1 <= hop <= 32 and ahead in FUTURE and rot > 0 and 1 <= seed_len <= 32):
        raise ValueError("Invalid horizons")
    seq = seed
    proposals = []
    uncert = []
    clamps = []
    t = torch.arange(1, hop + 1, dtype=torch.float32, device=v.device)[None, :, None]
    for start in range(0, lead, hop):
        a = []
        b = []
        for m in models:
            xy, d, var = decision_batch(
                m, v, seq[:, -33:], rot=rot, scale=scale, seed_len=seed_len, sign=sign
            )
            a.append(xy)
            b.append(var)
        if len(a) > 1:
            k = torch.stack(a)
            xy = k.mean(0)
            var = torch.stack(b).mean(0) + k.var(0, unbiased=False).sum(-1)
        # Predict lateral displacement at a fixed geodesic distance.
        # The component parallel to the seed follows from the step budget.
        j = FUTURE.index(ahead)
        slope = (gain / ahead) * xy[:, j]
        r = slope.norm(dim=-1, keepdim=True)
        slope = slope / torch.clamp(r / 0.85, min=1.0)
        along = (1.0 - slope.square().sum(-1, keepdim=True)).clamp_min(0.0).sqrt()
        motion = norm(slope + along * d)
        l = min(lead - start, hop)
        pts = seq[:, None, -1] + t[:, :l] * motion[:, None]
        # Per-step diagnostics use only CT and the predictions.
        cv = torch.stack([var[:, j], var[:, 3], var[:, 6], r.squeeze(-1)], dim=1)
        uncert.append(cv[:, None].expand(-1, l, -1))
        proposals.append(pts)
        seq = torch.cat([seq[:, -33:], pts], 1)
    return torch.cat([seed[:, -1:]] + proposals, dim=1), torch.cat(uncert, dim=1)


@torch.inference_mode()
def extend(models, v, seed, lead=128, batch=32, **cfg):
    if not isinstance(models, (list, tuple)):
        models = [models]
    seed = np.asarray(seed, np.float32)
    if seed.ndim != 3 or seed.shape[1:] != (33, 3) or not len(seed) or not np.isfinite(seed).all():
        raise ValueError("seeds must have shape N x 33 x 3 and finite values")
    val = []
    diag = []
    for i in range(0, len(seed), batch):
        s = torch.as_tensor(seed[i : i + batch], device=v.device)
        a, b = extend_tensor(models, v, s, lead, **cfg)
        val.append(a.cpu().numpy())
        diag.append(b.cpu().numpy())
    return np.concatenate(val), np.concatenate(diag)


def certainty(diag):
    # Higher is better. This score is not a probability.
    return -(
        np.quantile(diag[:, :, 1], 0.8, axis=1) + 0.25 * np.quantile(diag[:, :, 2], 0.8, axis=1)
    )


def tracker(models, device="cpu", **cfg):
    def track(v, seeds, lead=128):
        ct = make_ct(v, device)
        p, d = extend(models, ct, seeds, lead=lead, **cfg)
        return p, certainty(d)

    return track
