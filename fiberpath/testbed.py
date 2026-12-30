"""Prepare, run and score are separate so latent trajectories can be sealed before scoring."""

from .data import *
from .geometry import *
import csv, time


def samplepaths(tile, lead):
    a = list(cases(tile, lead))
    return np.asarray([r[0] for r in a]), np.stack([r[1] for r in a]), np.stack([r[2] for r in a])


def batchtest(tile, fn, lead=64):
    keys, seeds, truth = samplepaths(tile, lead)
    start = time.perf_counter()
    pred, confidence = fn(volume(tile), seeds, lead)
    secs = time.perf_counter() - start
    rows = [
        dict(id=int(k), tile=tile.key, lead=lead, confidence=float(q), **evaluate_path(p, g))
        for k, p, g, q in zip(keys, pred, truth, confidence, strict=True)
    ]
    return rows, pred, secs


def report(rows):
    filtered = [x for x in rows if x["endpoint"] != None]
    return dict(
        n=len(rows),
        ok=sum(z["ok"] for z in rows),
        passrate=round(np.mean([z["ok"] for z in rows]).item(), 3),
        median_hd=round(float(np.median([z["hd95"] for z in filtered])), 2),
        median_end=round(float(np.median([z["endpoint"] for z in filtered])), 2),
        best_half=round(
            float(
                np.mean(
                    [
                        z["ok"]
                        for z in sorted(rows, key=lambda s: -s["confidence"])[: len(rows) // 2]
                    ]
                )
            ),
            3,
        ),
    )


def devtest(group="dev"):
    assert group in ("dev", "tune")
    for t in groups()[group]:
        for f in [straight, template]:
            for lead in [64, 128]:
                a, p, s = batchtest(t, f, lead)
                print(f.__name__, t.key, lead, report(a), round(s, 3), flush=True)


if __name__ == "__main__":
    devtest()
