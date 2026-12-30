"""Blind experiment I/O. No scoring code is called by predict or seal.

The materialize step clips and resamples reference polylines once. Its only
outputs are IDs and 33 visible seed points. No hidden endpoints, path lengths,
confidence hints or image-derived features are passed to the tracker.
"""

import argparse
import json
import sys
import time
from pathlib import Path
import numpy as np
from .data import CACHE, ROOT, select, volume, tracks, verify_extra, verify_source
from .follow import extend, make_ct, restore, setup
from .geometry import straight, template
from .profiles import PROFILES, TRACE
from .retrieve import checksum
from .transfer import EXAMPLES

TEST = ("blind", "scroll3", "more5")
SETTINGS = (
    "data.py",
    "experiment.py",
    "net.py",
    "geometry.py",
    "profiles.py",
    "follow.py",
    "join.py",
    "repair.py",
    "meet.py",
    "candidates.py",
    "transfer.py",
    "link_truth.py",
    "margins.py",
    "reference.py",
    "reference_links.py",
    "reference_nd.py",
    "retrieve.py",
    "evaluation.py",
    "reference_manifest.json",
    "extra_sources.json",
    "extra_sha256.json",
    "transfer_sources.json",
    "single.py",
    "single.json",
    "train.py",
    "reference_batch.py",
    "dev.py",
    "testbed.py",
    "probe.py",
)
BASELINES = ("chains", "base", "pr3170")


def write(path, doc):
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_text(
        json.dumps(doc, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf8"
    )


def read(path):
    return json.loads(path.read_bytes())


def weights():
    shipped = ROOT / "weights" / "scroll1.safetensors"
    return shipped if shipped.is_file() else CACHE / "fits" / "release1" / "net80000.safetensors"


def config_hash(files=SETTINGS):
    return {s: checksum(Path(__file__).with_name(s)) for s in files}


def manifest(root):
    return {
        p.relative_to(root).as_posix(): checksum(p) for p in sorted(root.rglob("*")) if p.is_file()
    }


def real_tiles(groups):
    for name in groups:
        if name == "modern":
            continue
        for t in select(name):
            yield name, t


def modern_examples():
    return sorted(read(EXAMPLES / "manifest.json"))


def visible(t):
    seq = [(k, p[:33].copy()) for k, p in tracks(t) if len(p) >= 97]
    if not seq:
        raise ValueError(f"No eligible seed in {t.key}")
    return np.array([s[0] for s in seq], dtype=np.int64), np.stack([s[1] for s in seq])


def materialize(d, groups):
    """Separate command. No prediction files or weight access required."""
    verify_source()
    dest = d / "seeds"
    dest.mkdir(parents=True, exist_ok=True)
    for g in groups:
        if g != "modern":
            verify_extra(g)
    for _, t in real_tiles(groups):
        ids, p = visible(t)
        np.savez_compressed(dest / (t.key + ".npz"), ids=ids, seeds=p)
    if "modern" in groups:
        for key, a in read(EXAMPLES / "manifest.json").items():
            folder = EXAMPLES / key
            for kind in ("ct", "seed"):
                if checksum(folder / (kind + ".npy")) != a[kind]:
                    raise ValueError("Changed external input")
            p = np.load(folder / "seed.npy", allow_pickle=False)
            np.savez_compressed(dest / (key + ".npz"), ids=np.array([0]), seeds=p[None])
    write(d / "inputs.json", dict(groups=list(groups), seeds=manifest(dest)))
    print("Seed files written. No scoring or predictions.", flush=True)


def seedfile(d, k):
    with np.load(d / "seeds" / (k + ".npz"), allow_pickle=False) as a:
        if set(a.files) != {"ids", "seeds"}:
            raise ValueError("Unexpected seed data")
        ids = a["ids"]
        p = a["seeds"]
    if p.shape != (len(ids), 33, 3) or not np.isfinite(p).all():
        raise ValueError("Bad seed file")
    return ids, p


def cases(d, groups):
    for g, t in real_tiles(groups):
        yield (g, t.key, t, volume(t), *seedfile(d, t.key))
    if "modern" in groups:
        for key in modern_examples():
            ct = np.load(EXAMPLES / key / "ct.npy", allow_pickle=False, mmap_mode="r")
            yield ("modern", key, None, ct, *seedfile(d, key))


def tensor_digest(a):
    import hashlib

    b = np.ascontiguousarray(a)
    return hashlib.sha256(b.data).hexdigest()


def batch_predict(d, groups, role, device, model_path=None, resume=False):
    inputs = read(d / "inputs.json")
    if list(groups) != inputs["groups"] or manifest(d / "seeds") != inputs["seeds"]:
        raise ValueError("Seed list mismatch")
    if (d / "sealed.json").is_file():
        raise FileExistsError("Run already locked")
    base = d / "predictions" / role
    run = d / ("protocol_" + role + ".json")
    settings = dict(code=config_hash(), role=role, groups=list(groups), device=device)
    if role != "simple":
        setup(device)
        w = model_path or weights()
        settings.update(weights=checksum(w))
        model = restore(w, device)
    if run.exists():
        if not resume or settings != read(run):
            raise RuntimeError("Start a fresh experiment")
    else:
        write(run, settings)
    if role == "links":
        from .reference_links import load_reference

        load_reference()
    for group, key, t, v, ids, seeds in cases(d, groups):
        if role == "links" and t is None:
            continue
        output = base / key
        stats = output / "done.json"
        if stats.exists() and resume:
            continue
        output.mkdir(exist_ok=True, parents=True)
        record = dict(group=group, key=key, ct=tensor_digest(v))
        tick = time.monotonic()
        horizon = 64 if t is None else 128
        if role == "simple":
            for fn in (straight, template):
                before = time.monotonic()
                pred, conf = fn(v, seeds, horizon)
                record[fn.__name__] = round(time.monotonic() - before, 4)
                np.savez_compressed(
                    output / (fn.__name__ + ".npz"), ids=ids, paths=pred, confidence=conf
                )
        if role == "follow":
            ct = make_ct(v, device)
            pred, diag = extend(model, ct, seeds, lead=horizon, **TRACE)
            del ct
            np.savez_compressed(output / "fiberpath.npz", ids=ids, paths=pred, aux=diag)
        if role == "links":
            record.update(link_predict(output, t, v, model, device))
        record["elapsed"] = round(time.monotonic() - tick, 4)
        write(stats, record)
        print(role, key, "finished", flush=True)


def link_predict(output, t, v, model, device):
    from .reference_links import ZONES, unpack, pack, prep, cleanup
    from .repair import prepare
    from .join import reconcile, assemble

    source = ZONES / t.key
    files = {m: source / (m + "_post.npz") for m in BASELINES}
    files["input"] = source / "chains.npz"
    stats = {"controls": {m: checksum(p) for m, p in files.items()}}
    for m in BASELINES:
        # Pin actual exported controls alongside our outputs.
        (output / (m + ".npz")).write_bytes(files[m].read_bytes())
    src = unpack(files["input"])
    black = prep(v)
    ct = make_ct(v, device)
    a = time.monotonic()
    cfg = PROFILES["balanced"]
    if any(p.max_gap != cfg.max_gap or p.support != cfg.support for p in PROFILES.values()):
        raise ValueError("All policies require the same input graph")
    tips, pairs, pred, features, budget = prepare(
        src, ct, model, min_support=cfg.support, max_gap=cfg.max_gap, **TRACE
    )
    del ct
    stats["proposal_seconds"] = round(time.monotonic() - a, 4)
    for name, policy in PROFILES.items():
        a = time.monotonic()
        if len(pairs):
            links, audit = reconcile(src, tips, pairs, pred, features, v.shape[::-1], policy)
        else:
            links = []
            audit = {}
        parts = assemble(src, links)
        out = cleanup(parts, black)
        stats[name] = dict(seconds=round(time.monotonic() - a, 4), links=len(links))
        pack(output / (name + "_raw.npz"), parts)
        pack(output / (name + ".npz"), out)
        if name == "balanced" and len(pairs):
            # This file also supports review of abstentions, without labels.
            np.savez_compressed(
                output / "audit.npz",
                pairs=pairs,
                owner=tips.owner,
                side=tips.side,
                tip=tips.xyz,
                budget=budget,
                link_ids=[k[0] for k in links],
                **features,
                **audit,
            )
    return stats


def seal(d, groups, extras=False):
    if (d / "sealed.json").exists():
        raise FileExistsError("Seal exists")
    inputs = read(d / "inputs.json")
    if inputs["groups"] != list(groups) or manifest(d / "seeds") != inputs["seeds"]:
        raise ValueError("Inputs changed")
    src = config_hash()
    methods = ["simple", "follow", "links"]
    protocols = {m: read(d / ("protocol_" + m + ".json")) for m in methods}
    if any(s["code"] != src for s in protocols.values()):
        raise ValueError("Protocol changed")
    if protocols["follow"]["weights"] != protocols["links"]["weights"]:
        raise ValueError("Unmatched models")
    for _, key, t, v, ids, seeds in cases(d, groups):
        ct = tensor_digest(v)
        for m in methods:
            if m == "links" and t is None:
                continue
            srcdir = d / "predictions" / m / key
            r = read(srcdir / "done.json")
            if r["ct"] != ct:
                raise ValueError("Inconsistent CT")
            if m == "links":
                names = list(PROFILES) + list(BASELINES)
            else:
                names = ["straight", "template"] if m == "simple" else ["fiberpath"]
            if any(not (srcdir / (q + ".npz")).is_file() for q in names):
                raise ValueError("Incomplete run")
    doc = dict(inputs=inputs, protocols=protocols, predictions=manifest(d / "predictions"))
    if extras:
        comp = d / "comparator"
        for _, key, t, v, ids, seeds in cases(d, groups):
            if (
                read(comp / (key + ".json"))["ct"] != tensor_digest(v)
                or not (comp / (key + ".npz")).is_file()
            ):
                raise ValueError("Missing or mismatched comparator output")
        comp_version = read(comp / "config.json")["sources"]
        if not comp_version or any(src[k] != v for k, v in comp_version.items()):
            raise ValueError("Comparator changed")
        doc["comparator"] = manifest(comp)
    write(d / "sealed.json", doc)
    print("Predictions sealed", checksum(d / "sealed.json"))


def verify(d):
    row = read(d / "sealed.json")
    if manifest(d / "predictions") != row["predictions"]:
        raise ValueError("Predictions changed")
    if manifest(d / "seeds") != row["inputs"]["seeds"]:
        raise ValueError("Seeds changed")
    if row["protocols"]["follow"]["code"] != config_hash():
        raise ValueError("Protocol changed")
    if "comparator" in row and manifest(d / "comparator") != row["comparator"]:
        raise ValueError("Reference changed")
    return row["inputs"]["groups"]


def parser():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stage", choices=["materialize", "simple", "follow", "links", "seal", "score"])
    ap.add_argument("--groups", nargs="+", default=[*TEST, "modern"])
    ap.add_argument("--name", default="december")
    ap.add_argument("--model", type=Path)
    ap.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--extra", action="store_true", help="also pin optional comparator")
    return ap


def main():
    args = parser().parse_args()
    if not args.name.isalnum():
        raise ValueError("Use a short experiment name")
    d = CACHE / "trials" / args.name
    if args.stage == "materialize":
        materialize(d, args.groups)
    elif args.stage == "seal":
        seal(d, args.groups, args.extra)
    elif args.stage == "score":
        from .evaluation import evaluate

        evaluate(d)
    else:
        batch_predict(d, args.groups, args.stage, args.device, args.model, args.resume)


if __name__ == "__main__":
    main()
