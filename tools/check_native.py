"""Exercise a real .vcobj import and read-only export with villa's C++ tools."""

from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory
from itertools import chain
import argparse
import json
import math
import shutil
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fiberpath.store import publish_locally, to_reference


def verify(run, ingest, export, ref=None):
    exe = shutil.which(export)
    if not exe:
        raise FileNotFoundError("Cannot find vc_object_export")
    total = 0
    worst = 0.0
    with TemporaryDirectory(prefix="fiberpath-native-") as stage:
        root = Path(stage)
        db = root / "test.vcobj"
        report = publish_locally(run, db, ingest, reference=ref)
        files = sorted((run / "proposals").glob("*.json"))
        assert len(files) == report["fibers"] and len(files)
        for i, p in enumerate(files):
            obj = json.loads(p.read_bytes())
            obj = to_reference(
                obj,
                obj["coordinates"]["volume_uuid"],
                report["volume_id"],
                report["scale_factor"],
            )
            out = root / f"{i:06d}.json"
            subprocess.run(
                [exe, "--db", str(db), "--uuid", obj["uuid"], "--output", str(out)],
                check=True,
                capture_output=True,
            )
            dest = json.loads(out.read_bytes())
            assert dest["uuid"] == obj["uuid"]
            assert dest["coordinates"]["volume_uuid"] == report["volume_id"]
            assert dest["coordinates"]["scale_factor"] == report["scale_factor"]
            assert len(dest["line_points"]) == len(obj["line_points"])
            total += len(obj["line_points"])

            def coords(doc):
                return chain(
                    doc["line_points"], (q["position"] for q in doc["control_points"])
                )

            for a, b in zip(coords(obj), coords(dest), strict=True):
                worst = max(worst, math.dist(a, b))
    if worst > 0.001:
        raise ValueError("Coordinate mismatch larger than 0.001 level-0 voxel")
    print(
        json.dumps(
            dict(
                fibers=len(files),
                points=total,
                max_coordinate_distance=worst,
                scale=report["scale_factor"],
            )
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--ingest", default="vc_object_ingest")
    parser.add_argument("--export", default="vc_object_export")
    parser.add_argument("--reference", nargs=2, metavar=("VOLUME", "L0_PER_VOXEL"))
    args = parser.parse_args()
    verify(args.run, args.ingest, args.export, args.reference)
