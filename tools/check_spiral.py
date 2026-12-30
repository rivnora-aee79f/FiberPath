"""Round-trip a proposal set through villa's real spiral-fitting input stage.

Run this *in the villa environment* with vc_object_store and spiral-fitting
dependencies installed. The test creates isolated stores, reads a snapshot,
and checks coordinates after the actual fiber materializer. It runs no optimizer.
"""

from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fiberpath.store import publish_locally, to_reference


def check(run, ingest, reference, level, folder):
    from object_store_inputs import (
        InputRequest,
        open_store,
        read_snapshot,
        materialize_fibers,
    )

    path = folder / f"check-{level}-{bool(reference)}.vcobj"
    info = publish_locally(run, path, ingest, reference)
    config = dict(
        object_store_location=str(path),
        object_store_author="FiberPath",
        object_store_link_timeout_s=300,
    )
    req = InputRequest(
        fit_volume_uuid=info["volume_id"], fit_volume_level=level, outer_shell="off"
    )
    with open_store(config, read_only=True) as store:
        snap = read_snapshot(store, req)
        objects, links, counts = materialize_fibers(
            store, snap, {}, min_point_spacing=0
        )
        decimated, _, _ = materialize_fibers(store, snap, {}, min_point_spacing=4)
    if len(objects) != info["fibers"] or len(decimated) != len(objects):
        raise ValueError("Missing fiber in the spiral inputs")
    maximum = 0.0
    n = 0
    retained = 0
    factor = info["scale_factor"] * (2**level)
    for file in sorted((run / "proposals").glob("*.json")):
        doc = json.loads(file.read_bytes())
        obj = to_reference(
            doc,
            doc["coordinates"]["volume_uuid"],
            info["volume_id"],
            info["scale_factor"],
        )
        ref = np.asarray(doc["line_points"], dtype=float) / factor
        uid = obj["uuid"]
        pts = objects[uid]["points"]
        if len(pts) != len(ref):
            raise ValueError("Unexpected trimming by control span")
        n += len(pts)
        retained += len(decimated[uid]["points"])
        for col in [pts, decimated[uid]["points"]]:
            if not col:
                raise ValueError("Empty curve")
            ids = sorted(col)
            xyz = np.asarray([col[i]["p"] for i in ids])
            if not np.isfinite(xyz).all():
                raise ValueError("Non-finite result")
            # villa's xyz_to_fit_zyx rounds its fit frame to float32. Check
            # exactly against that representation, including high-Z tiles.
            if not np.array_equal(xyz, ref[ids].astype(np.float32)):
                raise ValueError(f"Unexpected fit-frame rounding in {uid}")
            zyx = np.asarray([col[i]["zyx"] for i in ids])
            if not np.array_equal(zyx, xyz[:, ::-1]):
                raise ValueError(f"Inconsistent axis order in {uid}")
            maximum = max(maximum, float(np.linalg.norm(xyz - ref[ids], axis=1).max()))
    print(
        json.dumps(
            dict(
                fibers=len(objects),
                points=n,
                spacing4=retained,
                factor=factor,
                level=level,
                max_error=maximum,
            )
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument(
        "spiral_fitting", type=Path, help="trusted villa/spiral-fitting checkout"
    )
    p.add_argument("--ingest", default="vc_object_ingest")
    p.add_argument(
        "--all-blocks",
        action="store_true",
        help="Check the 23 outputs of tools/export.py --all at level 0",
    )
    args = p.parse_args()
    sys.path.insert(0, str(args.spiral_fitting.resolve()))
    if args.all_blocks:
        runs = sorted(args.run.glob("s[35]_*"))
        if len(runs) != 23 or not all((x / "proposals").is_dir() for x in runs):
            p.error("Expected 23 block directories created by tools/export.py --all")
        for run in runs:
            print(run.name, flush=True)
            with TemporaryDirectory(prefix="fiberpath-check-") as tmp:
                check(run, args.ingest, None, 0, Path(tmp))
    else:
        with TemporaryDirectory(prefix="fiberpath-check-") as tmp:
            for frame, level in [(None, 0), (None, 2), (("test-registered-ds4", 4.0), 0)]:
                check(args.run, args.ingest, frame, level, Path(tmp))
