"""Explore only development or internal validation data. Never reads a held-out crop."""

from .data import *
from .geometry import evaluate_path, straight, template
from .testbed import report
from .follow import setup, restore, extend, make_ct, certainty
import sys, argparse, torch, collections, time


def inputs(t):
    cases0 = list(cases(t, 64))
    lookup = {k: r for k, _, r in cases(t, 128)}
    seeds = np.stack([s for k, s, r in cases0])
    return seeds, [(k, g, lookup.get(k, None)) for k, s, g in cases0]


def measure(t, items, pred, diag, method="net"):
    rows = []
    for l in [64, 128]:
        probs = certainty(diag[:, :l]) if diag.ndim == 3 else diag
        for i, (k, p1, p2) in enumerate(items):
            g = p1 if l == 64 else p2
            if g is None:
                continue
            r = dict(
                tile=t.key,
                id=k,
                method=method,
                lead=l,
                confidence=float(probs[i]),
                **evaluate_path(pred[i, : l + 1], g),
            )
            rows.append(r)
    return rows


def show(m, rows, tm):
    def line(lead):
        a = [x for x in rows if x["lead"] == lead]
        z = report(a)
        ok = sum(x["ok3"] for x in a)
        lo = sum(x["ok5"] for x in a)
        return f"{z['ok']}/{z['n']} ({ok}..{lo}) HD{z['median_hd']:.2f} E{z['median_end']:.2f} half{z['best_half']:.3f}"

    print(m, "64", line(64), "128", line(128), "s", round(tm, 2), flush=True)


def store_results(dest, t, pred, diag, items, rows):
    dest.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(dest / (t.key + ".npz"), paths=pred, aux=diag, ids=[x[0] for x in items])
    (dest / (t.key + ".json")).write_text(json.dumps(rows), encoding="utf8")


def evaluate(group, device, spec, baselines=False, save=True):
    assert group in ("dev", "tune", "newdev", "newtune", "largetune", "largedev")
    setup(device)
    tt = select(group)
    meta = {t: inputs(t) for t in tt}

    def run(name, fn):
        since = time.perf_counter()
        rows = []
        for t in tt:
            a, y = meta[t]
            p, c = fn(t, a)
            r = measure(t, y, p, c, name)
            rows.extend(r)
            if save:
                store_results(CACHE / "dev" / group / name, t, p, c, y, r)
        show(name, rows, time.perf_counter() - since)

    if baselines:
        for f in [straight, template]:
            run(f.__name__, lambda t, a: f(volume(t), a, 128))
    ct = {t: make_ct(volume(t), device) for t in tt}
    for name, files, config in spec:
        m = [restore(f, device) for f in files]
        run(name, lambda t, a: extend(m, ct[t], a, lead=128, **config))


def find(s):
    name, idx = s.split(":")
    return CACHE / "fits" / name / ("net" + idx + ".safetensors")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--group",
        default="tune",
        choices=["dev", "tune", "newdev", "newtune", "largetune", "largedev"],
    )
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--models", nargs="+", default=["pilot2:6000"])
    ap.add_argument("--baseline", action="store_true")
    ap.add_argument("--extra", action="store_true")
    o = ap.parse_args()
    spec = []
    for m in o.models:
        path = find(m)
        prefix = m.replace(":", "_") + "_"
        spec.append((prefix + "d", [path], {}))
        if o.extra:
            for hop, ahead in [
                (4, 4),
                (4, 8),
                (4, 12),
                (6, 12),
                (8, 12),
                (8, 16),
                (12, 12),
                (12, 16),
                (16, 16),
            ]:
                spec.append((prefix + f"h{hop}_a{ahead}", [path], dict(hop=hop, ahead=ahead)))
    evaluate(o.group, o.device, spec, o.baseline)
