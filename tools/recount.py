"""Recount the packaged score rows using Python alone. No CT, PyTorch or network."""

import csv
import hashlib
import io
import json
from collections import Counter, defaultdict
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
RESULT = ROOT / "results"
GROUPS = ("scroll3", "blind", "more5")
METHODS = (
    "chains",
    "base",
    "pr3170",
    "tangent",
    "precise",
    "balanced",
    "explore",
    "bilateral",
)


def require(cond, why):
    if not cond:
        raise ValueError(why)


def rows(pack, name):
    with pack.open(name + ".csv") as raw:
        yield from csv.DictReader(io.TextIOWrapper(raw, encoding="utf8", newline=""))


def digest(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def validate():
    sealed = json.loads((RESULT / "sealed.json").read_bytes())
    source = sealed["protocols"]["follow"]
    for name, h in source["code"].items():
        require(digest(ROOT / "fiberpath" / name) == h, "Source changed: " + name)
    require(
        digest(ROOT / "weights/scroll1.safetensors") == source["weights"],
        "Wrong weights",
    )
    print(f"{len(source['code'])} frozen source files and the model match the seal.")
    with ZipFile(RESULT / "scores.zip") as z:
        hashes = json.loads(z.read("digests.json"))
        for name, h in hashes.items():
            with z.open(name) as handle:
                require(
                    hashlib.file_digest(handle, "sha256").hexdigest() == h,
                    "Bad table: " + name,
                )
        gaps = defaultdict(Counter)
        matched = defaultdict(Counter)
        tiles = defaultdict(Counter)
        for r in rows(z, "gaps"):
            if r["radius"] != "4":
                continue
            good = int(r["supported"]) == 1
            require(
                not good
                or (
                    r["kind"] == "same"
                    and r["ordered"] == "1"
                    and float(r["hd95"]) <= 4.0001
                    and float(r["endpoint_jump"]) <= 8.0001
                ),
                "Invalid pass",
            )
            outcome = "supported" if good else r["kind"]
            key = r["group"], r["method"]
            gaps[key][outcome] += 1
            tiles[key + (r["tile"],)][outcome] += 1
            if float(r["edge"]) >= 40 and float(r["length"]) <= 40:
                matched[key][outcome] += 1
        win = defaultdict(Counter)
        for r in rows(z, "windows"):
            win[r["group"], r["method"], r["span"]][int(r["ok"])] += 1
        seed = defaultdict(Counter)
        for r in rows(z, "trajectories"):
            group = r["group"] if r["group"] != "modern" else r["tile"].split("_")[0]
            seed[group, r["method"], r["lead"]][int(r["ok"])] += 1

    def read_table(n):
        with (RESULT / (n + ".csv")).open(encoding="utf8", newline="") as f:
            yield from csv.DictReader(f)

    for r in read_table("bridges"):
        if r["subset"] != "all" or r["radius"] != "4":
            continue
        q = gaps[r["group"], r["method"]]
        for k in ("different", "unknown", "supported", "same"):
            require(
                q[k] == int(r["same_but_failed" if k == "same" else k]),
                "Bridge table mismatch",
            )
        require(q.total() == int(r["exported"]), "Export count mismatch")
    for r in read_table("coverage"):
        q = win[r["group"], r["method"], r["span"]]
        require(
            q.total() == int(r["n"]) and q[1] == int(r["ok"]), "Window table mismatch"
        )
    for r in read_table("continuation"):
        if r["subset"] != "all":
            continue
        q = seed[r["group"], r["method"], r["lead"]]
        require(
            q.total() == int(r["n"]) and q[1] == int(r["ok"]), "Continuation mismatch"
        )
    print(
        "Group     method       exported   pass  diff  same-fail  unknown   256 coverage"
    )
    for group in GROUPS:
        for m in METHODS:
            g = gaps[group, m]
            w = win[group, m, "256"]
            print(
                f"{group:9s} {m:12s} {g.total():8} {g['supported']:6} {g['different']:5} {g['same']:10} {g['unknown']:8}   {w[1]}/{w.total()}"
            )
        tt = sorted({k[2] for k in tiles if k[0] == group})
        for k in ("supported", "different", "unknown"):
            x = [
                tiles[group, "balanced", p][k] - tiles[group, "pr3170", p][k]
                for p in tt
            ]
            print(group, k, "paired difference", sum(x), "by block", x)
        for m in ("pr3170", "balanced"):
            v = matched[group, m]
            print("Interior, at most 40 voxels", group, m, v.total(), dict(v))
    print("All checked aggregates agree with the packaged case rows.")


if __name__ == "__main__":
    validate()
