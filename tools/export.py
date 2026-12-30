"""Read the exact balanced outputs without another inference run.

The archived curves are unreviewed. They use dataset coordinates. The separate
output store binding deliberately avoids claiming registration to another scan.
"""

from __future__ import annotations
import argparse
import hashlib
import io
import json
from pathlib import Path
import re
import sys
from zipfile import ZipFile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from fiberpath.formats import Grid, dump_json
from fiberpath.session import new_folder, save_wire, write_table

ARCHIVE = ROOT / "results" / "curves.zip"


def read_block(pack, key, manifest):
    raw = pack.read(key + ".npz")
    if hashlib.sha256(raw).hexdigest() != manifest[f"links/{key}/balanced.npz"]:
        raise ValueError("Unrecognized output for " + key)
    with np.load(io.BytesIO(raw), allow_pickle=False) as d:
        if set(d.files) != {"xyz", "family", "n", "ng", "gaps"}:
            raise ValueError("Bad array set")
        n, ng, fam, xyz, gaps = (d[k] for k in ("n", "ng", "family", "xyz", "gaps"))
    if (
        len(n) != len(ng)
        or n.sum() != len(xyz)
        or ng.sum() != len(gaps)
        or np.any(n < 2)
        or np.any(ng < 0)
        or not np.isfinite(xyz).all()
        or not np.isin(fam, [0, 1]).all()
    ):
        raise ValueError("Invalid curve arrays")
    return zip(
        np.split(xyz, n.cumsum()[:-1]),
        np.split(gaps, ng.cumsum()[:-1]),
        fam,
        strict=True,
    )


def export(pack, key, folder, manifest):
    sample, z, y, x, side = key.split("_")
    grid = Grid((int(x), int(y), int(z)), 1.0, sample + "-dataset-only")
    items = []
    points = 0
    links = 0
    for i, (p, g, f) in enumerate(read_block(pack, key, manifest)):
        if any(not 0 <= a < b < len(p) for a, b in g):
            raise ValueError("Bad gap indices")
        if np.any(p < 0) or np.any(p > int(side) - 1):
            raise ValueError("Line exceeds the tile")
        name = f"fiber_{i:05d}"
        uid = save_wire(
            folder / "proposals",
            name,
            p,
            grid,
            int(f),
            pins=g.ravel(),
            tag="unreviewed-automatic",
        )
        items.append(
            dict(
                trace=i,
                file=name + ".json",
                uuid=uid,
                family="VH"[f],
                gap_indices=" ".join(f"{a}-{b}" for a, b in g),
            )
        )
        points += len(p)
        links += len(g)
    write_table(folder / "chains.csv", items)
    record = dict(
        task="archived",
        profile="balanced",
        tile=key,
        grid=vars(grid),
        fibers=len(items),
        gaps=links,
        points=points,
        reviewed=False,
    )
    dump_json(folder / "summary.json", record)
    print(key, len(items), "fibers,", links, "bridges,", points, "points", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    target = ap.add_mutually_exclusive_group(required=True)
    target.add_argument("--list", action="store_true")
    target.add_argument("--tile")
    target.add_argument("--all", action="store_true")
    ap.add_argument("-o", "--out", type=Path)
    a = ap.parse_args()
    manifest = json.loads((ROOT / "results" / "sealed.json").read_bytes())[
        "predictions"
    ]
    keys = sorted(
        p.split("/")[1]
        for p in manifest
        if re.fullmatch(
            r"links/s[35]_[0-9]{5}_[0-9]{5}_[0-9]{5}_(256|512)/balanced[.]npz", p
        )
    )
    if len(keys) != 23:
        raise ValueError("Unexpected tile list")
    with ZipFile(ARCHIVE) as z:
        if sorted(z.namelist()) != [k + ".npz" for k in keys]:
            raise ValueError("Archive does not match the study")
        if a.list:
            for k in keys:
                print(k)
            return
        if not a.out:
            ap.error("Specify a fresh destination with -o")
        if a.tile and a.tile not in keys:
            ap.error("Unknown tile, use --list")
        with new_folder(a.out) as dest:
            if a.all:
                for key in keys:
                    sub = dest / key
                    sub.mkdir()
                    export(z, key, sub, manifest)
            else:
                export(z, a.tile, dest, manifest)


if __name__ == "__main__":
    main()
