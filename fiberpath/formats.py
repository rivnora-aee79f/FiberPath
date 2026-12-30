"""Read CT zones and exchange geometry with VC3D.

Public wire data and CLI triples are X,Y,Z. Arrays, slices and tensors are Z,Y,X.
Export is always a fresh geometry proposal. It carries no author, file path,
remote link, branch reference, optimization history or other input metadata.
"""

from __future__ import annotations
import hashlib, json, uuid
from dataclasses import dataclass
from pathlib import Path
import numpy as np
import tifffile
from .geometry import pointwise, path_length


@dataclass(frozen=True)
class Grid:
    origin: tuple[float, float, float] = (0.0, 0.0, 0.0)
    scale: float = 1.0
    volume_id: str | None = None

    def __post_init__(self):
        if np.asarray(self.origin).shape != (3,) or not np.isfinite(self.origin).all():
            raise ValueError("Supply three finite origin coordinates")
        if not np.isfinite(self.scale) or self.scale <= 0:
            raise ValueError("Scale must be positive")

    def local(self, xyz):
        return (
            (np.asarray(xyz, np.float64) - np.asarray(self.origin, np.float64)) / self.scale
        ).astype(np.float32)

    def native(self, p):
        return np.asarray(p, np.float64) * self.scale + np.asarray(self.origin, np.float64)


def triple(v, name):
    x = np.asarray(v)
    if x.shape != (3,) or not np.issubdtype(x.dtype, np.integer) or np.any(x < 0):
        raise ValueError(name + " requires three nonnegative integers in X Y Z order")
    return x.astype(np.int64)


def load_zone(
    path,
    *,
    level=0,
    offset=(0, 0, 0),
    size=None,
    origin=(0.0, 0.0, 0.0),
    scale=None,
    volume_id=None,
    window=None,
):
    """Slice a bounded region before materializing a Zarr array or .npy file."""
    p = Path(path)
    if level < 0:
        raise ValueError("Negative pyramid level")
    offset = triple(offset, "offset")
    if p.is_dir():
        import zarr

        try:
            node = zarr.open(str(p), mode="r")
        except (ValueError, KeyError, FileNotFoundError):
            if not (p / str(level)).is_dir():
                raise
            node = zarr.open(str(p / str(level)), mode="r")
        if not hasattr(node, "shape"):
            key = str(level)
            pyramids = node.attrs.get("multiscales", [])
            if pyramids:
                pyramid = pyramids[0]
                axes = pyramid.get("axes", [])
                if axes and [a.get("name") if isinstance(a, dict) else a for a in axes] != [
                    "z",
                    "y",
                    "x",
                ]:
                    raise ValueError("Require 3D Z,Y,X OME-Zarr axes")
                levels = pyramid["datasets"]
                if level >= len(levels):
                    raise ValueError("No such pyramid level")
                key = str(levels[level]["path"])

                def scaling(d):
                    tr = d.get("coordinateTransformations", [])
                    if any(
                        q.get("type") == "translation" and np.any(np.asarray(q["translation"]) != 0)
                        for q in tr
                    ):
                        raise ValueError("Non-zero OME translations require regridding the input")
                    return next(
                        (np.array(q["scale"], float) for q in tr if q.get("type") == "scale"), None
                    )

                a, b = scaling(levels[0]), scaling(levels[level])
                if a is not None and b is not None:
                    ratio = b / a
                    if not np.all(np.isfinite(ratio)) or not np.allclose(ratio, ratio[0]):
                        raise ValueError("The tracker uses isotropic sampling")
                    if not np.allclose(b, b[0]):
                        raise ValueError("Regrid anisotropic CT first")
                    if scale is None:
                        scale = float(ratio[0])
            arr = node[key]
        else:
            arr = node
    elif p.suffix.lower() == ".npy":
        if level:
            raise ValueError("Use scale, not level, for an exported NumPy volume")
        arr = np.load(p, mmap_mode="r", allow_pickle=False)
    elif p.suffix.lower() in (".tif", ".tiff"):
        if level:
            raise ValueError("Use scale, not level, for TIFF")
        try:
            arr = tifffile.memmap(p, mode="r")
        except ValueError:
            arr = tifffile.imread(p)
    else:
        raise ValueError("Use a Zarr directory, TIFF stack or .npy volume")
    if len(arr.shape) != 3:
        raise ValueError("Expected a 3D CT volume in Z,Y,X order")
    shape = np.asarray(arr.shape[::-1], np.int64)
    high = shape if size is None else offset + triple(size, "size")
    if np.any(high > shape) or np.any(high - offset < 2):
        raise ValueError("Requested zone is empty, too small or out of bounds")
    roi = tuple(slice(int(a), int(b)) for a, b in zip(offset[::-1], high[::-1]))
    if (high - offset).prod(dtype=np.float64) * 4 > 2**31:
        raise ValueError(
            "This ROI needs over 2 GiB just for float CT. Choose --offset and --size for a smaller zone."
        )
    vol = np.asarray(arr[roi])
    if window is not None:
        a, b = map(float, window)
        if not np.isfinite([a, b]).all() or b <= a or not np.isfinite(vol).all():
            raise ValueError("Require a finite CT and an increasing window range")
        vol = (
            np.clip((vol.astype(np.float32) - a) * (255.0 / (b - a)), 0, 255)
            .round()
            .astype(np.uint8)
        )
    if vol.dtype != np.uint8:
        raise ValueError("For CT other than uint8 supply --window BLACK WHITE")
    scale = float(2**level if scale is None else scale)
    return vol, Grid(tuple(np.asarray(origin, dtype=float) + offset * scale), scale, volume_id)


def checked_line(x, name="line"):
    p = np.asarray(x, np.float64)
    if p.ndim != 2 or p.shape[1] != 3 or len(p) < 2 or not np.isfinite(p).all():
        raise ValueError("Expected finite XYZ coordinates for " + name)
    p = p[np.r_[True, np.any(p[1:] != p[:-1], axis=1)]]
    if len(p) < 2:
        raise ValueError("Degenerate geometry in " + name)
    return p


def read_fiber(doc, grid=Grid(), *, require_unbranched=False):
    if doc.get("type", "vc3d_fiber") != "vc3d_fiber" or doc.get("version", 1) not in (1, 3, 4):
        raise ValueError("Use a VC3D fiber version 1, 3 or 4")
    if require_unbranched and (doc.get("branches") or doc.get("adjacent_branches")):
        raise ValueError("Branched fibers cannot be joined as standalone chains")
    coords = doc.get("coordinates") or {}
    vid = coords.get("volume_uuid")
    scale = coords.get("scale_factor", 1)
    if scale != 1:
        raise ValueError("Convert input fiber coordinates to native level 0 before use")
    space = doc.get("vc_open_data_coordinate_space")
    if space:
        if not space.endswith("@L0") or "/" not in space:
            raise ValueError("Require SAMPLE/VOLUME@L0 when a coordinate space is specified")
        declared = space.split("/")[-1].removesuffix("@L0")
        if vid and vid != declared:
            raise ValueError("Inconsistent volume identifiers")
        vid = declared
    if vid and grid.volume_id and grid.volume_id != vid:
        raise ValueError("Fiber and CT volume identifiers disagree")
    controls = [a["position"] if isinstance(a, dict) else a for a in doc.get("control_points", [])]
    p = checked_line(doc.get("line_points") or controls)
    if len(controls) > 1:
        c = checked_line(controls, "controls")
        i, j = [int(np.argmin(np.linalg.norm(p - x, axis=1))) for x in c[[0, -1]]]
        if i == j:
            raise ValueError("Control points select an empty interval")
        p = p[i : j + 1] if i < j else p[j : i + 1][::-1]
    family = doc.get("hv_classification") or {}
    tag = family.get("manual_tag") or family.get("automatic_tag") or ""
    return dict(points=grid.local(p), family={"H": 1, "V": 0}.get(tag, -1), gaps=[], volume_id=vid)


def load_fibers(path, grid=Grid(), *, joining=False):
    path = Path(path)
    files = sorted(path.glob("*.json")) if path.is_dir() else [path]
    if not files:
        raise ValueError("No fiber JSON files")
    result = []
    for file in files:
        try:
            doc = json.loads(file.read_text(encoding="utf-8-sig"))
        except (UnicodeError, json.JSONDecodeError) as e:
            raise ValueError(f"Bad JSON: {file.name}") from e
        if not isinstance(doc, dict):
            raise ValueError("Use a file or directory of individual VC3D JSON objects")
        result.append(read_fiber(doc, grid, require_unbranched=joining))
    if len(set(t["volume_id"] for t in result if t["volume_id"])) > 1:
        raise ValueError("Mixed volume identifiers")
    return result


def seed_from(p, reverse=False):
    line = checked_line(p)
    if reverse:
        line = line[::-1]
    end = path_length(line)[-1]
    if end < 32.0 - 1.0e-5:
        raise ValueError("Need 32 voxels of measured path")
    return pointwise(line, np.maximum(0.0, end - 32.0 + np.arange(33)))


def inside(p, shape_xyz):
    a = np.asarray(p)
    return bool(np.isfinite(a).all() and (a >= 0).all() and (a <= np.asarray(shape_xyz) - 1).all())


def wire(p, grid=Grid(), family=-1, *, pins=(), tag="prediction"):
    """Produce a new v4 object with explicit controls, no fabricated VC optimization history."""
    x = grid.native(checked_line(p))
    ids = sorted({0, len(x) - 1, *[int(z) for z in pins]})
    if ids[0] < 0 or ids[-1] >= len(x):
        raise ValueError("Control pin out of bounds")
    key = hashlib.sha256(x.astype("<f8", copy=False).tobytes()).hexdigest()
    name = f"papyrus-fiber/{grid.volume_id}/{family}/{tag}/{key}"
    out = {
        "type": "vc3d_fiber",
        "version": 4,
        "uuid": str(uuid.uuid5(uuid.NAMESPACE_URL, name)),
        "coordinates": dict(volume_uuid=grid.volume_id, scale_factor=1),
        "control_points": [{"position": x[i].tolist()} for i in ids],
        "line_points": x.tolist(),
        "generation": 1,
        "tags": ["papyrus-fiber-tracker", tag],
    }
    if family in (0, 1):
        out["hv_classification"] = {"automatic_tag": "VH"[family], "manual_tag": ""}
    return out


def dump_json(path, obj):
    Path(path).write_text(
        json.dumps(obj, ensure_ascii=True, allow_nan=False, indent=2) + "\n", encoding="utf8"
    )
