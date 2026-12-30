"""Local tracking from a recent centreline and CT. No absolute coordinates in the network.
ZYX xyz-independent transverse frames are rotated at training time. Units are voxels.
"""

import math
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

SIZE = 32
PLANES = tuple(range(-16, 32, 2))
ANCHORS = (-16, -10, -5, 0)
FUTURE = (4, 8, 12, 16, 20, 24, 28, 32)


def norm(a):
    return F.normalize(a, dim=-1, eps=1.0e-6)


def basis(d, angle, mirror):
    k = F.one_hot(torch.argmin(torch.abs(d), dim=1), num_classes=3).float()
    a = norm(torch.cross(d, k, dim=-1))
    b = torch.cross(d, a, dim=-1)
    u = torch.cos(angle) * a + torch.sin(angle) * b
    w = torch.cross(d, u, dim=-1) * mirror
    return u, w


def linear_dir(history, l=16):
    d = history[:, -l - 1 :]
    a = torch.arange(d.shape[1], device=d.device, dtype=d.dtype)
    return norm((d * (a - a.mean())[None, :, None]).sum(1))


def grid(dev):
    a = torch.arange(SIZE, device=dev, dtype=torch.float32) - (SIZE - 1) / 2
    return torch.stack(torch.meshgrid(a, a, indexing="ij"), dim=-1)


def gaussian(q, coords, sigma):
    r2 = ((q[:, :, None, None, :] - coords) ** 2).sum(-1)
    return torch.exp(-r2 / (2 * sigma**2))


def project(a, base, u, w):
    return torch.stack([((a - base[:, None]) * v[:, None]).sum(-1) for v in [u, w]], dim=-1)


def make_ct(vol, dvc):
    return torch.from_numpy(np.ascontiguousarray(vol).copy()).to(dvc, dtype=torch.float32)[
        None, None
    ]


def sample_3d(vol, center, d, u, w, coords, drift=0.0):
    if vol.ndim != 5 or vol.shape[0:2] != (1, 1):
        raise ValueError("one CT volume required")
    dev = vol.device
    n = len(center)
    plane = coords[None, :, :, 0:1] * u[:, None, None] + coords[None, :, :, 1:2] * w[:, None, None]
    offsets = torch.as_tensor(PLANES, device=dev, dtype=torch.float32).view(1, -1, 1, 1, 1) + drift
    xyz = center[:, None, None, None] + plane[:, None] + d[:, None, None, None] * offsets
    sc = 2 / (torch.tensor(vol.shape[2:], device=dev, dtype=torch.float32) - 1)
    loc = (xyz * sc - 1).flip(-1)
    a = F.grid_sample(
        vol,
        loc.reshape(1, n * len(PLANES), SIZE, SIZE, 3),
        mode="bilinear",
        align_corners=True,
        padding_mode="border",
    )
    return a.reshape(n, len(PLANES), SIZE, SIZE)


def collate(vol, history, angle, mirror, noise=False, predicted=None):
    """A fixed-radius stack of local slices, guide projections and coordinate channels."""
    dev = vol.device
    n = len(history)
    coord = grid(dev)
    normal = linear_dir(history)
    step = normal
    c = history[:, -1]
    if noise:
        blur = torch.rand(n, 1, device=dev)
        step = norm(normal + torch.randn_like(normal) * (0.022 + 0.13 * blur))
        d = torch.randn_like(c)
        delta = (d - (d * step).sum(-1, keepdim=True) * step) * (0.2 + 1.6 * blur)
        c = c + delta
        drift = torch.rand(n, 1, 1, 1, 1, device=dev) * 1.8 - 0.9
    else:
        drift = 0.0
        if predicted is not None:
            step = predicted
    u, w = basis(step, angle, mirror)
    im = sample_3d(vol, c, step, u, w, coord, drift)
    hist = history[:, [int(a) - 1 for a in ANCHORS]]
    anchor = project(hist, c, u, w)
    if noise:
        anchor = anchor + torch.randn_like(anchor) * (0.16 + 0.50 * blur[:, None])
        # An off-centre guide is plausible, but it should never encode the future.
        anchor = anchor + project((c - delta)[:, None], c, u, w) * (-0.78 * blur[:, None])
    hot = gaussian(anchor, coord, 1.65)
    mu = im.mean((1, 2, 3), keepdim=True)
    sd = torch.sqrt(((im - mu) ** 2).mean((1, 2, 3), keepdim=True) + 12**2)
    im = (im - mu) / sd
    if noise:
        im = im * (0.80 + 0.4 * torch.rand(n, 1, 1, 1, device=dev)) + 0.22 * torch.randn(
            n, 1, 1, 1, device=dev
        )
        im = im + torch.randn_like(im) * (0.14 * torch.rand(n, 1, 1, 1, device=dev))
    xy = coord.moveaxis(-1, 0).expand(n, 2, SIZE, SIZE) / 12.0
    r = (xy**2).sum(1, keepdim=True)
    features = torch.cat([im, hot, xy, r, torch.exp(-r * 6.0)], dim=1)
    return features, (c, step, u, w)


def cblock(n, m, k=3, s=1):
    return nn.Sequential(
        nn.Conv2d(n, m, k, stride=s, padding=k // 2, bias=False),
        nn.BatchNorm2d(m),
        nn.SiLU(inplace=True),
    )


class Res(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.f = nn.Sequential(
            cblock(n, n), nn.Conv2d(n, n, 3, padding=1, bias=False), nn.BatchNorm2d(n)
        )

    def forward(self, x):
        return F.silu(x + self.f(x))


class Follower(nn.Module):
    """2D encoder that mixes successive tangent-aligned CT planes as channels."""

    def __init__(self, width=32):
        super().__init__()
        self.width = width
        w = width
        m = w * 2
        self.first = nn.Sequential(cblock(32, w), Res(w))
        self.encoder = nn.Sequential(cblock(w, m, 3, 2), Res(m), Res(m))
        self.body = nn.Sequential(cblock(m, m, 3, 2), Res(m), Res(m))
        self.decode1 = nn.Sequential(cblock(m * 2, m), Res(m))
        self.decode2 = nn.Sequential(cblock(w + m, w), Res(w), nn.Conv2d(w, len(FUTURE), 1))

    def forward(self, x):
        a = self.first(x)
        b = self.encoder(a)
        e = self.body(b)
        up = lambda h: F.interpolate(h, scale_factor=2, mode="bilinear", align_corners=False)
        z = self.decode1(torch.cat([b, up(e)], 1))
        return self.decode2(torch.cat([a, up(z)], 1)).flatten(2)


def loss(logits, targets, dev):
    coords = grid(dev)
    g = gaussian(targets, coords, 1.25).flatten(2)
    mask = (targets.abs().amax(-1) < 15.2).float()
    q = g / g.sum(-1, keepdim=True).clamp_min(1.0e-8)
    prob = F.log_softmax(logits.float(), dim=-1)
    weight = torch.tensor([1.0, 1.3, 1.3, 1.1, 0.9, 0.75, 0.65, 0.55], device=dev) * mask
    ce = -(q * prob).sum(-1)
    loc = prob.exp() @ coords.reshape(-1, 2)
    err = (loc - targets).norm(dim=-1)
    objective = ((ce + 0.14 * err) * weight).sum() / weight.sum().clamp_min(1.0)
    return objective, err.detach().mean(0)


def decision_batch(net, v, seeds, rot=4, scale=1.0, seed_len=16, sign=1):
    n = seeds.shape[0]
    dev = v.device
    a = torch.arange(rot, device=dev, dtype=torch.float32).view(-1, 1)
    theta = (a * (2 * math.pi / rot)).repeat_interleave(n, 0)
    m = (1.0 - 2 * (a % 2)).repeat_interleave(n, 0) * sign
    ss = seeds.repeat(rot, 1, 1)
    d = linear_dir(ss, seed_len)
    inp, (c, t, u, w) = collate(v, ss, theta, m, predicted=d)
    logits = net(inp).float()
    p = F.softmax(logits * scale, -1)
    xy = grid(dev).reshape(-1, 2)
    coords = p @ xy
    var = (p @ xy.square() - coords.square()).sum(-1).clamp_min(0.0)
    lateral = (coords[:, :, 0:1] * u[:, None] + coords[:, :, 1:2] * w[:, None]).view(
        rot, n, len(FUTURE), 3
    )
    spread = var.view(rot, n, -1).mean(0) + lateral.var(0, unbiased=False).sum(-1)
    return lateral.mean(0), d[:n], spread
