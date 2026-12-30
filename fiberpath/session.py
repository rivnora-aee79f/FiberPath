"""Proposals, local review and explicit acceptance. Input files are never changed."""

from __future__ import annotations
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
import csv
import json
import tempfile
from contextlib import contextmanager

import numpy as np
from .formats import Grid, inside, wire, dump_json, seed_from, checked_line
from .geometry import path_length


@contextmanager
def new_folder(target):
    target = Path(target)
    if target.exists() or target.is_symlink():
        raise FileExistsError(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".fiberpath-", dir=target.parent) as tmp:
        folder = Path(tmp) / "result"
        folder.mkdir()
        yield folder
        if target.exists() or target.is_symlink():
            raise FileExistsError(target)
        folder.rename(target)


def write_table(path, rows, fields=None):
    if fields is None:
        fields = list(rows[0]) if rows else []
    with Path(path).open("w", encoding="utf8", newline="") as f:
        w = csv.DictWriter(f, fields, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def save_wire(folder, name, line, grid, family, **options):
    folder.mkdir(exist_ok=True, parents=True)
    obj = wire(line, grid, family, **options)
    file = folder / (name + ".json")
    if file.exists():
        raise FileExistsError(file)
    dump_json(file, obj)
    return obj["uuid"]


def propose_extensions(
    volume,
    grid,
    traces,
    model,
    device,
    out,
    steps=64,
    reverse=False,
    include_uncertain=False,
    review=12,
):
    """Extend one terminal end per input. Abstain on out-of-bounds or uncertain results."""
    from .follow import extend, make_ct, certainty
    from .profiles import TRACE, REJECT_ABOVE

    if steps not in REJECT_ABOVE:
        raise ValueError("Expected 64 or 128 steps")
    ready = []
    rows = []
    cards = []
    for i, t in enumerate(traces):
        path = t["points"][::-1] if reverse else t["points"]
        row = dict(
            index=i + 1,
            status="too_short",
            steps=steps,
            uncertainty="",
            folder="",
            uuid="",
        )
        rows.append(row)
        if path_length(path)[-1] < 32.0 - 1e-5:
            continue
        hist = seed_from(path)
        if not inside(hist, volume.shape[::-1]):
            row["status"] = "seed_outside"
            continue
        ready.append((i, hist))
    if ready:
        seeds = np.ascontiguousarray(np.stack([h for i, h in ready])[:, :, ::-1])
        pred, diag = extend(model, make_ct(volume, device), seeds, lead=steps, **TRACE)
        risk = -certainty(diag)
        for j, (i, hist) in enumerate(ready):
            src = traces[i]
            path = src["points"][::-1] if reverse else src["points"]
            new = pred[j, :, ::-1]
            row = rows[i]
            if not np.isfinite(risk[j]):
                raise ValueError("Non-finite uncertainty")
            row["uncertainty"] = round(float(risk[j]), 6)
            if not inside(new, volume.shape[::-1]):
                row["status"] = "outside"
                continue
            certain = risk[j] <= REJECT_ABOVE[steps]
            row["status"] = "proposed" if certain else "uncertain"
            if not certain and not include_uncertain:
                continue
            full = np.concatenate([path, new[1:]])
            folder = "proposals" if certain else "review_only"
            row["folder"] = folder
            row["uuid"] = save_wire(
                out / folder,
                f"extension_{i + 1:06d}",
                full,
                grid,
                src["family"],
                pins=(len(path) - 1,),
                tag="continuation" if certain else "uncertain",
            )
            if len(cards) < review:
                cards.append(
                    dict(
                        index=i + 1,
                        left=hist,
                        right=None,
                        link=new,
                        score=float(risk[j]),
                        length=float(steps),
                        status=row["status"],
                    )
                )
    write_table(out / "extensions.csv", rows)
    if cards:
        from .review import gallery

        gallery(out, volume, cards, None, len(rows))
    counts = {
        s: sum(r["status"] == s for r in rows)
        for s in sorted(set(r["status"] for r in rows))
    }
    dump_json(
        out / "summary.json",
        dict(
            task="continuation",
            steps=steps,
            end="first" if reverse else "last",
            uncertainty_limit=REJECT_ABOVE[steps],
            grid=asdict(grid),
            total=len(rows),
            counts=counts,
        ),
    )
    return counts


def fragment_payload(t):
    return dict(
        family=int(t.get("family", -1)),
        points=np.asarray(t["points"]).tolist(),
        gaps=[[int(u), int(v)] for u, v in t.get("gaps", [])],
    )


def encode_plan(grid, sources, links):
    data = dict(
        version=1,
        grid=asdict(grid),
        sources=[fragment_payload(t) for t in sources],
        links=[
            dict(
                id=int(i) + 1,
                a=[int(x) for x in a],
                b=[int(x) for x in b],
                points=np.asarray(p).tolist(),
            )
            for i, a, b, p in links
        ],
    )
    payload = json.dumps(
        data, separators=(",", ":"), sort_keys=True, allow_nan=False
    ).encode()
    return sha256(payload).hexdigest(), payload


def export_chains(folder, traces, grid, include_all=False, tag="bridge-proposal"):
    rows = []
    count = 0
    for k, t in enumerate(traces):
        merged = bool(t["link_indices"])
        if not merged and not include_all:
            continue
        pins = [i for span in t["gaps"] for i in span]
        uid = save_wire(
            folder / "proposals",
            f"chain_{k + 1:06d}",
            t["points"],
            grid,
            t["family"],
            pins=pins,
            tag=tag if merged else "unchanged",
        )
        count += 1
        rows.append(
            dict(
                uuid=uid,
                file=f"chain_{k + 1:06d}.json",
                family={0: "V", 1: "H", -1: ""}[t["family"]],
                length=round(float(path_length(t["points"])[-1]), 3),
                fragments=" ".join(
                    f"{i + 1}{'R' if side else 'F'}" for i, side in t["fragments"]
                ),
                link_ids=" ".join(str(i + 1) for i in t["link_indices"]),
                gap_indices=" ".join(f"{a}-{b}" for a, b in t["gaps"]),
            )
        )
    write_table(
        folder / "chains.csv",
        rows,
        ("uuid", "file", "family", "length", "fragments", "link_ids", "gap_indices"),
    )
    return count


def inspectable(traces, ct, model, policy, **cfg):
    """Use the same frozen stages as repair.process and keep the two unmerged paths for inspection."""
    from .repair import prepare, process
    from .join import reconcile, assemble

    if policy.mode != "crosscheck":
        return process(traces, ct, model, policy, **cfg)
    tips, pairs, pred, features, budget = prepare(
        traces, ct, model, min_support=policy.support, max_gap=policy.max_gap, **cfg
    )
    if len(pairs):
        links, audit = reconcile(
            traces, tips, pairs, pred, features, np.array(ct.shape[-3:][::-1]), policy
        )
    else:
        links = []
        audit = dict(
            reason=np.array([], dtype=str), cost=np.empty(0), margin=np.empty(0)
        )
    return assemble(traces, links), dict(
        links=links,
        tips=tips,
        pairs=pairs,
        features=features,
        budget=budget,
        pred=pred,
        **audit,
    )


def evidence(audit, k):
    """Unblended continuation past each opposing tip, including the 12-voxel check."""
    if "pred" not in audit:
        return {}
    i, j = audit["pairs"][k]
    feat = audit["features"]
    stop = int(np.ceil(feat["arc"][k] + 12))
    if stop > min(audit["budget"][i], audit["budget"][j]):
        raise ValueError("Review requested an unpredicted interval")
    return dict(
        forward_path=audit["pred"][i, : stop + 1],
        backward_path=audit["pred"][j, : stop + 1],
        mean_miss=float(feat["miss_avg"][k]),
        arm_miss=float(feat["cross_worst"][k]),
        fragments=[int(audit["tips"].owner[q]) + 1 for q in (i, j)],
    )


def propose_links(
    volume,
    grid,
    traces,
    model,
    device,
    out,
    profile="balanced",
    review=24,
    include_all=False,
):
    """Produce suggestions. Rejected pairs never enter the export path."""
    from .follow import make_ct
    from .repair import process
    from .profiles import TRACE, PROFILES

    if not traces:
        raise ValueError("Need one or more input fragments")
    if any(not inside(t["points"], volume.shape[::-1]) for t in traces):
        raise ValueError(
            "A fragment is outside this CT crop. Check XYZ origin, scale and extent."
        )
    policy = PROFILES[profile]
    run = inspectable if review else process
    chains, audit = run(traces, make_ct(volume, device), model, policy, **TRACE)
    pair_ids = audit["pairs"]
    tips = audit["tips"]
    links = audit["links"]
    digest, raw = encode_plan(grid, traces, links)
    (out / "plan.json").write_bytes(raw)
    counts = {}
    metrics = (
        "gap",
        "alignment",
        "forward",
        "miss_avg",
        "tip_worse",
        "cross_late",
        "cross_worst",
        "peak",
        "bend",
    )

    def rnd(x):
        return round(float(x), 6) if np.isfinite(x) else ""

    rows = []
    for k, (i, j) in enumerate(pair_ids):
        state = str(audit["reason"][k])
        counts[state] = counts.get(state, 0) + 1
        rows.append(
            dict(
                link_id=k + 1,
                left=int(tips.owner[i]) + 1,
                side_left=int(tips.side[i]),
                right=int(tips.owner[j]) + 1,
                side_right=int(tips.side[j]),
                decision=state,
                cost=rnd(audit["cost"][k]),
                margin=rnd(audit["margin"][k]),
                **{s: rnd(audit["features"][s][k]) for s in metrics},
            )
        )
    write_table(
        out / "candidates.csv",
        rows,
        (
            "link_id",
            "left",
            "side_left",
            "right",
            "side_right",
            "decision",
            "cost",
            "margin",
            *metrics,
        ),
    )
    total = export_chains(out, chains, grid, include_all)
    if review and links:
        from .review import gallery

        cards = []
        ordered = sorted(links, key=lambda x: (-rows[x[0]]["gap"], x[0]))
        for ix, a, b, p in ordered[:review]:
            i, j = pair_ids[ix]

            # Only show actually measured input. Padding used by the network
            # beyond the end of a short fragment is never colored as evidence.
            def observed(k):
                return tips.history[k, max(0, 32 - int(tips.support[k])) :]

            cards.append(
                dict(
                    index=ix + 1,
                    left=observed(i),
                    right=observed(j),
                    link=p,
                    score=rows[ix]["cost"],
                    length=rows[ix]["gap"],
                    status="proposed",
                    **evidence(audit, ix),
                )
            )
        gallery(out, volume, cards, digest, len(links))
    record = dict(
        task="repair",
        profile=profile,
        policy=asdict(policy),
        grid=asdict(grid),
        plan=digest,
        fragments=len(traces),
        candidate_pairs=len(pair_ids),
        decisions=counts,
        proposed=len(links),
        exported=total,
        with_unchanged=include_all,
    )
    dump_json(out / "summary.json", record)
    return record


def load_plan(folder):
    folder = Path(folder)
    raw = (folder / "plan.json").read_bytes()
    digest = sha256(raw).hexdigest()
    if digest != json.loads((folder / "summary.json").read_bytes())["plan"]:
        raise ValueError("Plan changed since review")
    obj = json.loads(raw)
    if obj["version"] != 1:
        raise ValueError("Unexpected plan version")
    traces = []
    for t in obj["sources"]:
        p = np.asarray(t["points"], dtype=float)
        if p.ndim != 2 or p.shape[1] != 3 or len(p) < 2 or not np.isfinite(p).all():
            raise ValueError("Invalid source polyline")
        traces.append(dict(points=p, gaps=t["gaps"], family=int(t["family"])))
    links = [
        (int(x["id"]) - 1, tuple(x["a"]), tuple(x["b"]), checked_line(x["points"]))
        for x in obj["links"]
    ]
    return digest, Grid(**obj["grid"]), traces, links


def apply_votes(folder, selection, out, include_all=False):
    """Combine explicitly approved links, with no edits to the original traces."""
    from .join import assemble

    digest, grid, traces, links = load_plan(folder)
    decisions = json.loads(Path(selection).read_text(encoding="utf-8-sig"))
    if decisions.get("plan") != digest:
        raise ValueError("Selection belongs to a different plan")
    allow = decisions.get("approve")
    if not isinstance(allow, list) or any(type(k) is not int for k in allow):
        raise ValueError("Expected a list of integer link IDs")
    if not set(allow) <= set(k + 1 for k, *_ in links) or len(allow) != len(set(allow)):
        raise ValueError("Unknown or repeated link ID")
    keep = set(allow)
    chains = assemble(traces, [link for link in links if link[0] + 1 in keep])
    n = export_chains(out, chains, grid, include_all, tag="reviewed-bridge")
    record = dict(
        task="reviewed",
        grid=asdict(grid),
        plan=digest,
        approved=sorted(keep),
        omitted=len(links) - len(keep),
        exported=n,
    )
    dump_json(out / "summary.json", record)
    return record
