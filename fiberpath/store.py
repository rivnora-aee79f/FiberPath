"""Use the project's own importer. Only create new, private, local databases."""

from pathlib import Path
import json
import re
import shutil
import subprocess
import tempfile
import os
import math
import uuid


def to_reference(obj, source, volume, scale):
    """Change the declared frame only. Geometry remains in level-zero units."""
    frame = obj["coordinates"]
    if frame.get("volume_uuid") != source or frame.get("scale_factor") != 1:
        raise ValueError("Geometry does not match the source volume and scale")
    if source == volume and scale == 1:
        return obj
    if source == volume:
        raise ValueError(
            "Use a distinct reference-volume identifier when changing scale"
        )
    out = dict(obj)
    out["coordinates"] = dict(volume_uuid=volume, scale_factor=scale)
    out["uuid"] = str(
        uuid.uuid5(uuid.UUID(obj["uuid"]), f"reference/{volume}/{scale!r}")
    )
    return out


def publish_locally(run, destination, exe="vc_object_ingest", reference=None):
    dest = Path(destination)
    if dest.suffix.lower() != ".vcobj":
        raise ValueError("Use a .vcobj destination")
    if dest.exists() or dest.is_symlink():
        raise FileExistsError(dest)
    original = Path(run)
    directory = original / "proposals"
    files = sorted(directory.glob("*.json"))
    if not files:
        raise ValueError("No proposed fibers to import")
    tool = shutil.which(str(exe))
    if not tool:
        raise FileNotFoundError(
            "vc_object_ingest not found. Build the official tool or provide --ingest."
        )
    tool = str(Path(tool).resolve())
    source = json.loads((original / "summary.json").read_bytes())["grid"]["volume_id"]
    volume, scale = (reference[0], float(reference[1])) if reference else (source, 1.0)
    if (
        not source
        or not volume
        or not re.fullmatch("[A-Za-z0-9_][A-Za-z0-9_.-]*", volume)
    ):
        raise ValueError(
            "Provide a volume ID when tracing before importing to a native store"
        )
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError(
            "Require a positive, finite number of L0 voxels per reference voxel"
        )
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix=".fiberpath-objects-", dir=dest.parent
    ) as tmp:
        stage = Path(tmp)
        src = stage / "fibers"
        src.mkdir()
        for i, file in enumerate(files):
            # Portable relative paths for importer provenance.
            doc = to_reference(json.loads(file.read_bytes()), source, volume, scale)
            (src / f"proposal_{i + 1:06d}.json").write_text(
                json.dumps(doc, ensure_ascii=True, allow_nan=False), encoding="utf8"
            )
        command = [
            tool,
            "--db",
            "output.vcobj",
            "--author",
            "FiberPath",
            "--no-progress",
            "--volume-uuid",
            volume,
            "--scale-factor",
            str(scale),
            "--fiber",
            "fibers",
        ]
        r = subprocess.run(
            command,
            cwd=tmp,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        if r.returncode:
            raise RuntimeError("VC import failed: " + (r.stdout + r.stderr)[-1200:])
        result = stage / "output.vcobj"
        if not result.is_file() or result.stat().st_size == 0:
            raise RuntimeError("Importer produced no file")
        if any(x.stat().st_size for x in stage.glob("output.vcobj-wal")):
            raise RuntimeError("Store still has pending data")
        if dest.exists():
            raise FileExistsError(dest)
        # No overwrite, including if a concurrent process created the target.
        os.link(result, dest)
    return dict(fibers=len(files), volume_id=volume, scale_factor=scale)
