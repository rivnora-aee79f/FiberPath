"""A small offline CT tracing tool for papyrus fibers."""

from __future__ import annotations

from pathlib import Path
import argparse
from dataclasses import replace
import json

from .formats import load_zone, load_fibers
from .session import new_folder, propose_extensions, propose_links, apply_votes


def parser():
    ap = argparse.ArgumentParser(prog="python -m fiberpath", description=__doc__)
    tasks = ap.add_subparsers(dest="cmd", required=True)
    for task, help_text in [
        ("extend", "continue from 32 voxels of seed history"),
        ("repair", "reconnect fragments over gaps with two-sided CT evidence"),
        ("demo", "run the bundled real-CT fragment example"),
        ("approve", "assemble only manually selected proposals from a previous repair"),
        ("store", "import a result directory into a new .vcobj with vc_object_ingest"),
        ("detect", "extract AFV fragments and repair them directly from a CT zone"),
    ]:
        p = tasks.add_parser(
            task, help=help_text, description=help_text.capitalize() + "."
        )
        if task in ("approve", "store"):
            p.add_argument("run", type=Path, help="result directory")
            if task == "approve":
                p.add_argument("selection", type=Path, help="downloaded selection JSON")
                p.add_argument("--include-unchanged", action="store_true")
            else:
                p.add_argument(
                    "--ingest",
                    default="vc_object_ingest",
                    help="path to official VC3D import tool",
                )
                p.add_argument(
                    "--reference",
                    nargs=2,
                    metavar=("VOLUME", "L0_PER_VOXEL"),
                    help="bind to a registered fit volume with the same origin and axes, e.g. fit_scan 4",
                )
        else:
            if task != "demo":
                p.add_argument(
                    "volume", type=Path, help="ZYX .npy, TIFF or local OME-Zarr CT"
                )
                if task != "detect":
                    p.add_argument(
                        "fibers",
                        type=Path,
                        help="VC3D JSON, a directory of JSON files, or AFV NPZ",
                    )
                p.add_argument(
                    "--level", type=int, default=0, help="Zarr pyramid level"
                )
                p.add_argument(
                    "--origin",
                    type=float,
                    nargs=3,
                    default=(0.0, 0.0, 0.0),
                    metavar=("X", "Y", "Z"),
                    help="L0 XYZ of the very first voxel of the file",
                )
                p.add_argument(
                    "--offset",
                    type=int,
                    nargs=3,
                    default=(0, 0, 0),
                    metavar=("X", "Y", "Z"),
                    help="crop offset within the selected CT level",
                )
                p.add_argument(
                    "--size",
                    type=int,
                    nargs=3,
                    metavar=("X", "Y", "Z"),
                    help="crop extent in that level",
                )
                p.add_argument("--scale", type=float, help="L0 voxels per CT voxel")
                p.add_argument(
                    "--volume-id", help="native volume UUID from the scan metadata"
                )
                p.add_argument(
                    "--window",
                    type=float,
                    nargs=2,
                    metavar=("BLACK", "WHITE"),
                    help="required for CT other than uint8",
                )
            p.add_argument("--weights", type=Path, help="local .safetensors file")
            p.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
            p.add_argument(
                "--review",
                type=int,
                default=24,
                metavar="N",
                help="show up to N proposals in offline report, zero to disable",
            )
            if task == "extend":
                p.add_argument("--steps", type=int, choices=[64, 128], default=64)
                p.add_argument(
                    "--reverse",
                    action="store_true",
                    help="use first end of each input polyline",
                )
                p.add_argument(
                    "--include-uncertain",
                    action="store_true",
                    help="write uncertain results to review_only/",
                )
            else:
                p.add_argument(
                    "--profile",
                    choices=["precise", "balanced", "explore"],
                    default="balanced",
                )
                p.add_argument(
                    "--include-unchanged",
                    action="store_true",
                    help="also export untouched fragments",
                )
            if task == "detect":
                p.add_argument(
                    "--min-length",
                    type=float,
                    default=100.0,
                    help="apply the AFV length cutoff after linking",
                )
        p.add_argument(
            "-o",
            "--out",
            required=True,
            type=Path,
            help="new path, must not already exist",
        )
    return ap


def read_input(a):
    if a.cmd == "demo":
        where = Path(__file__).resolve().parents[1] / "example"
        data = json.loads((where / "grid.json").read_bytes())
        volume, grid = load_zone(
            where / "ct.npy",
            origin=data["origin"],
            volume_id=data["volume_id"],
            scale=data["scale"],
        )
        traces = load_fibers(where / "fragments", grid, joining=True)
    else:
        volume, grid = load_zone(
            a.volume,
            level=a.level,
            offset=a.offset,
            size=a.size,
            origin=a.origin,
            scale=a.scale,
            volume_id=a.volume_id,
            window=a.window,
        )
        if a.cmd == "detect":
            return volume, grid, []
        if a.fibers.suffix.lower() == ".npz":
            from .reference_links import unpack

            traces = unpack(a.fibers)  # AFV arrays use local ROI XYZ, not global L0
            if not traces:
                raise ValueError("Empty AFV chain archive")
        else:
            traces = load_fibers(a.fibers, grid, joining=a.cmd == "repair")
    found = {t.get("volume_id") for t in traces if t.get("volume_id")}
    if found and not grid.volume_id:
        grid = replace(grid, volume_id=next(iter(found)))
    return volume, grid, traces


def run(a):
    if a.out.exists() or a.out.is_symlink():
        raise FileExistsError(f"Choose a fresh output path: {a.out}")
    if a.cmd == "store":
        from .store import publish_locally

        return publish_locally(a.run, a.out, a.ingest, reference=a.reference)
    if a.cmd == "approve":
        with new_folder(a.out) as dest:
            return apply_votes(a.run, a.selection, dest, a.include_unchanged)
    import torch
    from .follow import restore, setup

    if a.review < 0:
        raise ValueError("--review must be nonnegative")
    if a.device == "auto":
        a.device = "cuda" if torch.cuda.is_available() else "cpu"
    if a.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable, use --device cpu")
    setup(a.device)
    file = (
        a.weights
        or Path(__file__).resolve().parents[1] / "weights" / "scroll1.safetensors"
    )
    if not file.is_file():
        raise FileNotFoundError(
            f"Supply --weights /path/to/scroll1.safetensors ({file.name} missing)"
        )
    volume, grid, traces = read_input(a)
    model = restore(file, a.device)
    with new_folder(a.out) as dest:
        if a.cmd == "extend":
            return propose_extensions(
                volume,
                grid,
                traces,
                model,
                a.device,
                dest,
                a.steps,
                a.reverse,
                a.include_uncertain,
                a.review,
            )
        if a.cmd == "detect":
            from .detect import detect_repair

            return detect_repair(
                volume,
                grid,
                model,
                a.device,
                dest,
                a.profile,
                a.review,
                a.min_length,
                a.include_unchanged,
            )
        return propose_links(
            volume,
            grid,
            traces,
            model,
            a.device,
            dest,
            a.profile,
            a.review,
            a.include_unchanged,
        )


def main():
    ap = parser()
    a = ap.parse_args()
    try:
        record = run(a)
    except (
        ValueError,
        FileNotFoundError,
        FileExistsError,
        RuntimeError,
        ImportError,
        PermissionError,
    ) as e:
        ap.error(str(e))
    print(json.dumps(record, indent=2, allow_nan=False))
    print(f"Saved {a.out}")


if __name__ == "__main__":
    main()
