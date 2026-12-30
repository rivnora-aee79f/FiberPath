"""Optional comparison against ScrollPrize/villa's neural single-fiber tracer.

Only the reader and loading adapters are local. The network, learned-frame
estimator, decision rule, integration, resumption and stop logic come from
the pinned upstream package. No retraining and no challenge checkout needed.
"""

from __future__ import annotations

import json
import hashlib
from pathlib import Path
from types import SimpleNamespace
import sys
import time
import argparse

import numpy as np
from scipy.ndimage import affine_transform
import torch
import torch.nn.functional as F
from .data import CACHE, ROOT, cumulative, resample
from .retrieve import checksum
from .geometry import direction, evaluate_path
from .experiment import cases, write, read, verify, tensor_digest
from .follow import setup

META = json.loads(Path(__file__).with_name("single.json").read_bytes())
SOURCE = CACHE / "single"
ADAPTED = CACHE / "single_adapter"
STORE = ROOT / "raw" / "reference"
FOLDER = "vesuvius/neural_tracing/tracers/"
CANDIDATES = 32
GATES = (0.7, 0.0)
LOCK = ("single.py", "single.json")


def acquire():
    from .reference import download

    base = (
        "https://raw.githubusercontent.com/ScrollPrize/villa/" + META["commit"] + "/vesuvius/src/"
    )
    for rel, h in META["files"].items():
        download(SOURCE / rel, base + rel, h)
    url = "https://huggingface.co/scrollprize/fiber_single_small/resolve/" + META["model"] + "/"
    for rel, h in META["weights"].items():
        download(STORE / rel, url + rel.removeprefix("single_"), h)
    # License notice for the local experimental checkout.
    from .reference import CODE, ORIGIN
    import subprocess

    if not (SOURCE / "LICENSE").is_file():
        subprocess.run(
            [
                "curl",
                "--proto",
                "=https",
                "--proto-redir",
                "=https",
                "-fsSL",
                ORIGIN + "LICENSE",
                "-o",
                str(SOURCE / "LICENSE"),
            ],
            check=True,
        )


class Normalize:
    def __init__(self, which, nonzero, eps):
        if which != "zscore" or nonzero:
            raise NotImplementedError
        self.eps = eps

    def __call__(self, image, inplace=True):
        dst = image if inplace else image.copy()
        dst -= np.mean(dst, dtype=np.float64)
        dst /= max(float(np.sqrt(np.mean(dst**2, dtype=np.float64))), self.eps)
        return dst

    def batch(self, image):
        sigma, mu = torch.std_mean(image, dim=(-3, -2, -1), correction=0, keepdim=True)
        return (image - mu) / sigma.clamp_min(self.eps)


def open_zarr(*a, **k):
    raise NotImplementedError("Benchmark uses in-memory crops only")


def adapt():
    # Do not modify installed packages. Build an isolated reproducible snapshot.
    for rel, h in META["files"].items():
        src = SOURCE / rel
        if checksum(src) != h:
            raise ValueError("Source mismatch " + rel)
        dst = ADAPTED / rel
        dst.parent.mkdir(exist_ok=True, parents=True)
        text = src.read_text(encoding="utf8")
        if rel.endswith("crop_sampling/normalization.py"):
            text = text.replace(
                "from vc_reader import cuda as vc_cuda, transforms as A",
                "from fiberpath import single as A\nfrom types import SimpleNamespace\nvc_cuda=SimpleNamespace(is_available=lambda: False)",
            )
            text = text.replace(
                "from vc_reader.reader import open_zarr", "from fiberpath.single import open_zarr"
            )
        if rel.endswith("fibers/data/observations.py"):
            text = text.replace(
                "import vc_reader.transforms as A", "from fiberpath import single as A"
            )
        if rel.endswith("fibers/heading_model/model.py"):
            text = text.replace("weights_only=False", "weights_only=True")
        if not dst.exists() or dst.read_text(encoding="utf8") != text:
            dst.write_text(text, encoding="utf8")
    if not (SOURCE / "LICENSE").exists():
        lic = CACHE / "reference" / "afv_ref" / "LICENSE"
        if lic.exists():
            (SOURCE / "LICENSE").write_bytes(lic.read_bytes())
    license_text = (SOURCE / "LICENSE").read_bytes()
    if b"MIT License" not in license_text:
        raise ValueError("Expected upstream license")
    (ADAPTED / "LICENSE").write_bytes(license_text)
    if str(ADAPTED) not in sys.path:
        sys.path.insert(0, str(ADAPTED))


def model_and_spec(device):
    for rel, h in META["weights"].items():
        if checksum(STORE / rel) != h:
            raise ValueError("Weights mismatch")
    adapt()
    from vesuvius.neural_tracing.tracers.models.model import config_from_checkpoint, build_model
    from vesuvius.neural_tracing.tracers.models.weights import conv_memory_format
    from vesuvius.neural_tracing.tracers.shared.crop_sampling.volume import CTVolumeSpec

    # The published checkpoint also stores numeric arrays for optimizer/RNG.
    allowed = [np._core.multiarray._reconstruct, np.ndarray, np.dtype]
    allowed.extend(type(np.dtype(x)) for x in ("int32", "int64", "float64", "float32", "uint32"))
    with torch.serialization.safe_globals(allowed):
        ck = torch.load(STORE / "single_last.pt", map_location="cpu", weights_only=True)
    head = STORE / "single_heading_model.pt"
    cfg = config_from_checkpoint(ck)
    if cfg.frame_checkpoint_sha256 != checksum(head):
        raise ValueError("Heading mismatch")
    cfg.frame_checkpoint = str(head)
    spec = CTVolumeSpec.from_dict(ck["vol_spec"])
    if spec.input_scale != 2.0:
        raise ValueError("Expected two CT samples per tracing voxel")
    model = build_model(cfg).to(device, memory_format=conv_memory_format(device))
    model.load_state_dict(ck["ema"], strict=True)
    model.eval()
    return model, spec


class LocalReader:
    """Affine trilinear reads on the original ZYX CT array with zero exterior."""

    def __init__(self, ct, device):
        self.array = ct
        self.shape = ct.shape
        self.dtype = ct.dtype
        self.device = device
        if device == "cuda":
            self.tensor = torch.as_tensor(
                np.array(ct, copy=True), device=device, dtype=torch.float32
            )[None, None]

    def read_affine_many(self, jobs, out):
        if self.device == "cpu" or np.prod(jobs[0][0]) < 50000:
            for (shape, origin, axes), dest in zip(jobs, out, strict=True):
                affine_transform(
                    self.array,
                    axes,
                    origin,
                    output_shape=shape,
                    output=dest,
                    order=1,
                    prefilter=False,
                    mode="grid-constant",
                    cval=0.0,
                )
            return
        for start in range(0, len(jobs), 3):
            part = jobs[start : start + 3]
            depth, height, width = part[0][0]
            n = len(part)
            # Convert the CTO reader's voxel-index affine to XYZ normalized coordinates.
            dims = np.array(self.shape, dtype=float) - 1.0
            ext = np.array([depth, height, width], float) - 1.0
            theta = []
            for shape, origin, axes in part:
                a = axes * ext[None] / dims[:, None]
                b = (origin * 2.0 + axes @ ext) / dims - 1.0
                theta.append(np.c_[a[::-1, ::-1], b[::-1]])
            mat = torch.as_tensor(np.stack(theta), device=self.device, dtype=torch.float32)
            grid = F.affine_grid(mat, (n, 1, depth, height, width), align_corners=True)
            values = F.grid_sample(
                self.tensor,
                grid.reshape(1, -1, height, width, 3),
                mode="bilinear",
                padding_mode="zeros",
                align_corners=True,
            )
            a = values.reshape(n, depth, height, width).cpu().numpy()
            for j, v in enumerate(a):
                out[start + j][:] = v


def batch(model, spec, reader, seeds, lead, gate, device):
    from vesuvius.neural_tracing.tracers.fibers.tracing.trace import FiberTracer, TraceParams
    from vesuvius.neural_tracing.tracers.fibers.frames.learned import predict_frames
    from vesuvius.neural_tracing.tracers.shared.reference import trace_history

    params = TraceParams(
        n_commit=8,
        max_len=(lead + 2.0) / spec.input_scale,
        confidence=gate,
        gate="full",
        precision="bf16" if device == "cuda" else "fp32",
        seed=0,
        forward_chunk=3,
    )
    tracer = FiberTracer(
        model,
        reader,
        spec,
        model.cfg.fine,
        n_history=model.cfg.n_history,
        params=params,
        device=device,
    )
    try:
        paths = np.ascontiguousarray(seeds[:, :, ::-1] / spec.input_scale, dtype=np.float64)
        tips = paths[:, -1]
        h = direction(paths)
        families = ["V" if abs(d[2]) > 2.0**-0.5 else "H" for d in h]
        frames = predict_frames(tracer.frame_predictor, reader, spec, tips, h, paths, families)
        states = []
        for p, frame, t, family in zip(paths, frames, h, families, strict=True):
            hist, mask = trace_history(p, tracer.n_history)
            states.append(
                dict(
                    observed_path=p,
                    frame=frame,
                    frame_policy=tracer.frame_policy,
                    hist=hist,
                    hmask=mask,
                    heading_start=0,
                    seed_pos=p[0],
                    seed_tangent=direction(p[:9], 8),
                    seed_age=cumulative(p)[-1],
                    seed_valid=True,
                    fiber_family=family,
                )
            )
        out, stops = tracer.trace(tips, h, initial_states=states, families=families)
        results = np.full((len(seeds), lead + 1, 3), np.nan, np.float32)
        for i, q in enumerate(out):
            p = q[:, ::-1] * spec.input_scale
            if not np.allclose(p[0], seeds[i, -1], atol=0.001, rtol=0):
                raise ValueError("Different start")
            n = min(lead, int(cumulative(p)[-1] + 1e-5))
            results[i, : n + 1] = resample(p, np.arange(n + 1))
        return results, stops
    finally:
        tracer.close()


def subset(key, ids):
    order = sorted(
        range(len(ids)), key=lambda j: hashlib.sha256(f"{key}/{ids[j]}/single".encode()).digest()
    )
    return np.array(order[:CANDIDATES])


@torch.inference_mode()
def predict(d, device):
    if (d / "sealed.json").exists():
        raise RuntimeError("Already sealed")
    setup(device)
    cfg = read(d / "inputs.json")
    root = d / "comparator"
    root.mkdir(parents=True, exist_ok=True)
    record = dict(sources={f: checksum(Path(__file__).with_name(f)) for f in LOCK}, device=device)
    path = root / "config.json"
    if path.exists() and read(path) != record:
        raise ValueError("Changed run settings")
    write(path, record)
    model, spec = model_and_spec(device)
    for group, key, t, v, ids, seeds in cases(d, cfg["groups"]):
        if (root / (key + ".json")).exists():
            continue
        j = subset(key, ids)
        lead = 64 if t is None else 128
        r = LocalReader(v, device)
        outputs = {"ids": ids[j]}
        start = time.monotonic()
        for g in GATES:
            data = []
            reasons = []
            for k in range(0, len(j), 6):
                a, b = batch(model, spec, r, seeds[j[k : k + 6]], lead, g, device)
                data.append(a)
                reasons.extend(b)
            tag = "default" if g > 0 else "relaxed"
            outputs[tag] = np.concatenate(data)
            outputs["stop_" + tag] = np.asarray(reasons, dtype=str)
        np.savez_compressed(root / (key + ".npz"), **outputs)
        del r
        write(
            root / (key + ".json"),
            dict(ct=tensor_digest(v), seconds=round(time.monotonic() - start, 3)),
        )
        print(key, "comparison complete", flush=True)


def score(d):
    from .evaluation import hidden, table

    groups = verify(d)
    if "comparator" not in read(d / "sealed.json"):
        raise ValueError("Comparator must be included at lock time")
    rows = []
    for group, key, t, v, ids, seeds in cases(d, groups):
        root = d / "comparator"
        if read(root / (key + ".json"))["ct"] != tensor_digest(v):
            raise ValueError("Mismatched data")
        j = subset(key, ids)
        y = hidden(t, key)
        with np.load(root / (key + ".npz"), allow_pickle=False) as npz:
            if not np.array_equal(ids[j], npz["ids"]):
                raise ValueError("Mismatched subset")
            for tag in ("default", "relaxed"):
                paths = npz[tag]
                for n, i in enumerate(ids[j]):
                    for lead in (64, 128):
                        if len(y[i]) < lead + 1:
                            continue
                        p = paths[n, : lead + 1]
                        rows.append(
                            dict(
                                group=group,
                                tile=key,
                                method="single_" + tag,
                                id=int(i),
                                lead=lead,
                                stop=npz["stop_" + tag][n],
                                complete=int(np.isfinite(p).all()),
                                **evaluate_path(p, y[i][: lead + 1]),
                            )
                        )
    table(d / "scores" / "single.csv", rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode", choices=["setup", "predict", "score"])
    ap.add_argument("--name", default="december")
    ap.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    opt = ap.parse_args()
    loc = CACHE / "trials" / opt.name
    if opt.mode == "setup":
        acquire()
    if opt.mode == "predict":
        predict(loc, opt.device)
    if opt.mode == "score":
        score(loc)
