"""Offline CT inspection with three real axes. Only the generated file is needed."""

from __future__ import annotations

import base64
import json
import io
from pathlib import Path

import numpy as np
from scipy.ndimage import map_coordinates
from PIL import Image

from .geometry import frame, unit, pointwise, path_length


def sample_xyz(ct, p):
    return map_coordinates(
        ct,
        np.moveaxis(p[..., ::-1], -1, 0),
        order=1,
        prefilter=False,
        mode="constant",
        cval=0,
        output=np.float32,
    )


def axes(ct, link):
    """One fixed right-handed frame. The first transverse axis maximizes
    intensity-gradient energy in a cylinder around the endpoint chord."""
    start, end = link[[0, -1]]
    tangent = unit((end - start).astype(float))
    if np.linalg.norm(tangent) < 0.99:
        raise ValueError("Coincident endpoints")
    a, b = frame(tangent)
    along = np.linspace(start, end, 19)
    yy, xx = np.mgrid[-7:8, -7:8]
    q = along[:, None, None] + a * yy[..., None] + b * xx[..., None]
    v = sample_xyz(ct, q)
    grad = np.stack(np.gradient(v, axis=(1, 2)), axis=-1).reshape(-1, 2)
    e = np.linalg.eigh(grad.T @ grad)[1][:, -1]
    u = e[0] * a + e[1] * b
    if u[np.argmax(abs(u))] < 0:
        u = -u
    return tangent, u, np.cross(tangent, u)


def sprite(a):
    mem = io.BytesIO()
    Image.fromarray(a).save(mem, format="PNG", compress_level=3)
    return "data:image/png;base64," + base64.b64encode(mem.getvalue()).decode("ascii")


def view(ct, case):
    """Two perpendicular longitudinal sections at 9 depths and five true cross sections."""
    p = case["link"].astype(float)
    center = (p[0] + p[-1]) / 2.0
    t, u, v = axes(ct, p)
    allpts = np.vstack([q for q in (case["left"], p, case["right"]) if q is not None])
    radius = int(max(48, np.ceil(np.max(np.abs((allpts - center) @ t))) + 5))
    extent = int(max(19, np.ceil(np.max(abs((p - center) @ np.stack([u, v], axis=1)))) + 7))
    width = radius * 4 + 1
    height = extent * 4 + 1
    row = np.linspace(-extent, extent, height)
    col = np.linspace(-radius, radius, width)
    base = center + col[None, :, None] * t
    parts = []
    for vertical, depth in [(u, v), (v, -u)]:
        coords = base + row[:, None, None] * vertical
        parts.append(np.concatenate([sample_xyz(ct, coords + depth * k) for k in range(-4, 5)]))
    longitudinal = np.concatenate(parts, axis=0)
    where = np.linspace(0, path_length(p)[-1], 5)
    mid = pointwise(p, where)
    axis = np.linspace(-14, 14, 85)
    stamps = sample_xyz(
        ct, mid[:, None, None] + axis[None, :, None, None] * u + axis[None, None, :, None] * v
    )
    pixels = longitudinal[longitudinal > 0]
    low, high = np.percentile(pixels, [1, 99.8]) if len(pixels) else (0, 255)
    tone = lambda img: (
        np.clip((img - low) * (255.0 / max(1.0, high - low)), 0, 255).round().astype("uint8")
    )

    def project(points):
        if points is None:
            return None
        q = (points - center) @ np.stack([t, u, v], axis=1)
        return q.round(3).tolist()

    return dict(
        index=int(case["index"]),
        status=case["status"],
        span=round(float(case["length"]), 2),
        score=round(float(case["score"]), 3),
        w=width,
        h=height,
        left=project(case["left"]),
        right=project(case["right"]),
        line=project(p),
        forward=project(case.get("forward_path")),
        backward=project(case.get("backward_path")),
        mean_miss=case.get("mean_miss"),
        arm_miss=case.get("arm_miss"),
        fragments=case.get("fragments"),
        origin=center.round(2).tolist(),
        slices=sprite(tone(longitudinal)),
        sections=sprite(tone(np.concatenate(stamps, axis=1))),
    )


def gallery(folder, ct, cards, digest, n):
    info = dict(plan=digest, total=int(n), cases=[view(ct, x) for x in cards])
    raw = json.dumps(info, allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")
    layout = Path(__file__).with_name("review.html").read_text(encoding="utf8")
    if layout.count("/*CASE_DATA*/null") != 1:
        raise ValueError("Review template missing")
    (folder / "review.html").write_text(layout.replace("/*CASE_DATA*/null", raw), encoding="utf8")
