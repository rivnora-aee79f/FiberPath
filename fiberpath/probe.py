"""Development-only anchor assignments for fragment links."""

from .data import select, volume, CACHE
from .dev import find
from .follow import setup, restore
from .meet import *
from .reference_links import ZONES, unpack
from .link_truth import AnchorIndex
import sys, time


def get(t, ct, models, label="pilot4", rot=2, read="chains"):
    tr = unpack(ZONES / t.key / (read + ".npz"))
    out = CACHE / "probe" / label / read / (t.key + ".npz")
    if not out.exists():
        out.parent.mkdir(exist_ok=True, parents=True)
        tips, pairs, p, d, feats = generate(tr, ct, models, rot=rot)
        np.savez_compressed(out, pairs=pairs, p=p, d=d)
    else:
        tips = make_tips(tr)
        with np.load(out, allow_pickle=False) as ar:
            pairs = ar["pairs"]
            p = ar["p"]
            d = ar["d"]
        if not np.array_equal(pairs, candidates(tips)):
            raise ValueError("stale cache")
        feats = meet_features(tips, pairs, p, d)
    return tr, tips, pairs, p, d, feats


def truth(t, tips, pairs, rad=4.0):
    idx = AnchorIndex(t)
    ma = [idx.assign(h[::-1, ::-1], radius=rad) for h in tips.history]
    y = np.full(len(pairs), -1, np.int32)
    for k, (i, j) in enumerate(pairs):
        x, z = ma[i], ma[j]
        if x is None or z is None:
            continue
        y[k] = int(x[0] == z[0] and z[2] * x[2] == -1 and (z[1] - x[1]) * z[2] > 0)
    return y


if __name__ == "__main__":
    setup("cuda")
    group = sys.argv[1]
    assert group in ["dev", "newdev", "tune", "newtune", "largedev", "largetune", "full1"]
    m = sys.argv[2] if len(sys.argv) > 2 else "pilot4:26500"
    read = sys.argv[3] if len(sys.argv) > 3 else "chains"
    model = restore(find(m), "cuda")
    for tile in select(group):
        since = time.monotonic()
        ct = make_ct(volume(tile), "cuda")
        tr, tips, pairs, p, d, f = get(tile, ct, model, m.split(":")[0], read=read)
        y = truth(tile, tips, pairs)
        print(
            tile.key,
            len(tr),
            len(pairs),
            "known,ordered",
            sum(y >= 0),
            sum(y == 1),
            "seconds",
            round(time.monotonic() - since, 2),
            flush=True,
        )
        del ct
