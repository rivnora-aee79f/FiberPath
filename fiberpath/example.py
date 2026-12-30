"""Rebuild the small, illustrative CT demo from the saved AFV inputs and public tile."""

from __future__ import annotations
import argparse
from pathlib import Path
from dataclasses import asdict
import numpy as np
from .data import select, volume, clip_trace, cumulative, CACHE
from .formats import Grid, dump_json, wire
from .reference_links import unpack
from .session import new_folder

TILE = "s3_00994_00494_01994_512"
CENTER = np.array([306, 390, 407])
WIDTH = 160
ENDPOINTS = [[339.51178, 414.43124, 409.20044], [272.88907, 365.44815, 404.76904]]


def segments(traces, lo):
    """Cut at inherited gaps and at the boundary of the small example block."""
    for k, obj in enumerate(traces):
        p = obj["points"]
        a = 0
        for b, stop in [*sorted(obj.get("gaps", [])), (len(p) - 1, len(p))]:
            if b > a:
                q = clip_trace(p[a : b + 1] - lo, WIDTH)
                if q is not None and len(q) > 1 and cumulative(q)[-1] >= 12:
                    yield k, a, q, obj["family"]
            a = stop


def create(dest, count=16):
    t = next(t for t in select("scroll3") if t.key == TILE)
    lo = CENTER - WIDTH // 2
    sl = tuple(slice(i, i + WIDTH) for i in lo[::-1])
    ct = volume(t)[sl]
    assert ct.shape == (WIDTH,) * 3
    grid = Grid(tuple(map(int, np.array(t.base[::-1]) + lo)), 1.0, "s3-example-only")
    tr = unpack(CACHE / "zones" / t.key / "chains.npz")
    # Region selected after scoring to show a successful long bridge. This
    # compact tutorial excludes most distractors and is no accuracy benchmark.
    arms = np.array(ENDPOINTS) - lo

    def closest(item):
        p = item[2][[0, -1]]
        return float(np.min(np.linalg.norm(arms[:, None] - p[None], axis=2)))

    items = sorted(segments(tr, lo), key=closest)[:count]
    with new_folder(dest) as folder:
        np.save(folder / "ct.npy", np.ascontiguousarray(ct), allow_pickle=False)
        (folder / "fragments").mkdir()
        audit = []
        for i, (k, a, path, family) in enumerate(items):
            name = f"fragment_{i + 1:02d}.json"
            doc = wire(path, grid, int(family), tag="afv-fragment")
            dump_json(folder / "fragments" / name, doc)
            audit.append(dict(file=name, chain=int(k), start=int(a)))
        dump_json(
            folder / "grid.json",
            dict(
                **asdict(grid),
                tile=t.key,
                offset_xyz=lo.tolist(),
                width=WIDTH,
                sources=audit,
            ),
        )
    print(f"Saved {len(items)} AFV segments and a {WIDTH}^3 CT crop")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    create(parser.parse_args().destination)
