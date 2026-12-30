"""Train on named development volumes, no downloaded model or learned preprocessing."""

import argparse, random, json, time, sys, hashlib, os
from .data import groups, tracks, CACHE, volume, verify_source, select, verify_extra
from .net import *
from safetensors.torch import save_file


def examples(t, dev):
    pts = []
    for k, p in tracks(t):
        if len(p) < 65:
            continue
        w = np.lib.stride_tricks.sliding_window_view(p, 65, axis=0).transpose(0, 2, 1)
        pts.append(w)
    h = torch.from_numpy(np.concatenate(pts)).to(dev)
    v = make_ct(volume(t), dev)
    return v, h


def getbatch(lib, m, dev, rng, weights=None):
    v, h = (
        lib[rng.randrange(len(lib))]
        if weights is None
        else rng.choices(lib, weights=weights, k=1)[0]
    )
    q = h[torch.randint(len(h), (m,), device=dev)]
    r = torch.rand(m, 1, 1, device=dev) < 0.5
    q = torch.where(r, q.flip(1), q)
    phi = 2 * math.pi * torch.rand(m, 1, device=dev)
    mir = (torch.randint(0, 2, (m, 1), device=dev) * 2 - 1).float()
    x, (c, step, u, w) = collate(v, q[:, :33], phi, mir, noise=True)
    target = project(q[:, [32 + d for d in FUTURE]], c, u, w)
    return x, target


def train(opt):
    assert opt.fit in ["dev", "scroll1", "largedev", "full1"]
    assert opt.seed > 0 and 0 < opt.steps <= 150000 and 0 < opt.batch <= 128
    assert opt.name.isalnum()
    verify_source()
    random.seed(opt.seed)
    np.random.seed(opt.seed)
    torch.manual_seed(opt.seed)
    gpu = opt.device == "cuda"
    dev = torch.device(opt.device)
    if gpu:
        torch.cuda.manual_seed_all(opt.seed)
        torch.cuda.set_per_process_memory_fraction(0.35)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    torch.set_num_threads(4)
    dest = CACHE / "fits" / opt.name
    dest.mkdir(exist_ok=False, parents=True)
    if opt.fit in ("full1", "largedev"):
        verify_extra(opt.fit)
    tiles = groups()["dev"] + groups()["tune"] if opt.fit == "scroll1" else select(opt.fit)
    lib = [examples(t, dev) for t in tiles]
    weights = [len(h) ** opt.sample_power for v, h in lib] if opt.sample_power else None
    params = dict(
        **vars(opt),
        tiles=[t.key for t in tiles],
        examples=[len(a) for _, a in lib],
        torch=torch.__version__,
        source_digest={
            s.name: hashlib.sha256(s.read_bytes()).hexdigest()
            for s in sorted(__import__("pathlib").Path(__file__).parent.glob("*.py"))
        },
    )
    (dest / "run.json").write_text(json.dumps(params, indent=2), encoding="utf8")
    model = Follower(opt.width).to(dev, memory_format=torch.channels_last).train()
    optim = torch.optim.AdamW(model.parameters(), lr=opt.lr, weight_decay=0.005, fused=gpu)
    sch = torch.optim.lr_scheduler.OneCycleLR(
        optim,
        max_lr=opt.lr,
        total_steps=opt.steps,
        pct_start=0.07,
        div_factor=10,
        final_div_factor=25,
    )
    print(opt.name, dev, params["tiles"], params["examples"], flush=True)
    progress = dest / "loss.jsonl"
    since = time.monotonic()
    cum = torch.zeros(9, device=dev)
    n = 0
    for i in range(1, opt.steps + 1):
        x, y = getbatch(lib, opt.batch, dev, random, weights)
        optim.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=gpu):
            out = model(x.contiguous(memory_format=torch.channels_last))
        objective, err = loss(out, y, dev)
        objective.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
        optim.step()
        sch.step()
        cum += torch.cat([objective.detach().reshape(1), err])
        n += 1
        if i % 250 == 0 or i in (1, 25, 100, opt.steps):
            scores = (cum / n).cpu().numpy().round(4)
            if not np.isfinite(scores).all():
                raise ValueError("training diverged")
            item = dict(
                step=i,
                elapsed=round(time.monotonic() - since, 2),
                loss=float(scores[0]),
                err=scores[1:].tolist(),
                maxMB=torch.cuda.max_memory_allocated() // 2**20 if gpu else 0,
            )
            with progress.open("a") as f:
                f.write(json.dumps(item) + "\n")
            print(
                i,
                item["elapsed"],
                round(item["loss"], 4),
                np.round(scores[1::2], 2),
                item["maxMB"],
                flush=True,
            )
            cum.zero_()
            n = 0
        if i % opt.checkpoint == 0 or i == opt.steps:
            target = dest / (f"net{i}.safetensors")
            save_file(
                {k: t.contiguous().cpu() for k, t in model.state_dict().items()},
                str(target),
                metadata={
                    "width": str(opt.width),
                    "training": opt.fit,
                    "seed": str(opt.seed),
                    "iteration": str(i),
                },
            )
            print("saved", target.name, flush=True)
        if opt.pause and i % 20 == 0:
            if gpu:
                torch.cuda.synchronize()
            time.sleep(opt.pause)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--seed", type=int, default=3107)
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--width", type=int, default=32)
    ap.add_argument("--batch", type=int, default=48)
    ap.add_argument("--lr", type=float, default=0.0016)
    ap.add_argument("--checkpoint", type=int, default=1500)
    ap.add_argument("--pause", type=float, default=0.04)
    ap.add_argument("--fit", default="dev")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--sample-power", type=float, default=0.0)
    train(ap.parse_args())
