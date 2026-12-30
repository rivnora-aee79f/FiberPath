"""One bounded CT zone to final VC3D fibers, using the optional public AFV detector."""

from dataclasses import asdict
from tempfile import TemporaryDirectory
import numpy as np
import torch

from .reference import load_reference, detector, detect_one, extract
from .reference_links import pack, prep, detail
from .session import propose_links, load_plan, save_wire, write_table
from .join import assemble
from .formats import dump_json


def initial_chains(ct, device, folder):
    from afv_cpu_ops.extend.stitch import Stitcher

    if min(ct.shape) < 128:
        raise ValueError("AFV requires at least 128 voxels on every axis")
    if max(ct.shape) > 512:
        raise ValueError("Select a zone no larger than 512 per axis for AFV")
    if device == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.415)
    model = detector(device)
    probs = detect_one(model, ct, device)
    del model
    if device == "cuda":
        torch.cuda.empty_cache()
    segments = extract(probs)
    origin = np.zeros(3, int)
    shape = np.array(ct.shape[::-1])
    with TemporaryDirectory(dir=folder, prefix="afv-") as tmp:
        stitch = Stitcher(tmp)
        try:
            stitch.add_block("block-0", origin.tolist(), shape.tolist(), segments, (origin, shape))
            return stitch.stitched()
        finally:
            stitch.close()


def detect_repair(ct, grid, model, device, dest, profile, review, length, include_all):
    if not np.isfinite(length) or length < 0:
        raise ValueError("Length cutoff must be nonnegative")
    load_reference()
    from afv_cpu_ops.cleanup import clean

    traces = initial_chains(ct, device, dest)
    pack(dest / "fragments.npz", traces)
    if not traces:
        raise ValueError("AFV found no fragments here")
    # Keep raw proposals separate. Users can reject selected links and export
    # those unthinned chains independently, without re-running AFV.
    temp = dest / "unfiltered"
    temp.mkdir()
    report = propose_links(ct, grid, traces, model, device, temp, profile, review, include_all)
    _, _, _, chosen = load_plan(temp)
    post = clean(assemble(traces, chosen), 45.0, length, prep(ct), 16.0)
    post.sort(key=lambda x: -np.linalg.norm(np.diff(x["points"], axis=0), axis=1).sum())
    pack(dest / "clean.npz", post)
    records = []
    for i, obj in enumerate(post):
        pins = [v for pair in obj["gaps"] for v in pair]
        name = f"fiber_{i + 1:06d}"
        uid = save_wire(
            dest / "proposals",
            name,
            obj["points"],
            grid,
            obj["family"],
            pins=pins,
            tag="automatic-trace",
        )
        records.append(
            dict(
                file=name + ".json",
                uuid=uid,
                family="VH"[obj["family"]],
                gap_indices=" ".join(f"{a}-{b}" for a, b in obj["gaps"]),
            )
        )
    write_table(dest / "chains.csv", records, ("file", "uuid", "family", "gap_indices"))
    record = dict(
        task="detect",
        profile=profile,
        grid=asdict(grid),
        input_fragments=len(traces),
        unfiltered_links=report["proposed"],
        exported=len(post),
        min_length=float(length),
        **detail(post),
    )
    dump_json(dest / "summary.json", record)
    return record
