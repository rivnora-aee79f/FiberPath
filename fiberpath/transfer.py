"""Prepare an external agreement study on published VC3D fibers.
No network access in inference or scoring. The withheld paths are kept apart.
"""

import sys, json, re, hashlib, subprocess, time, concurrent.futures, itertools
import numpy as np
from pathlib import Path
from .data import CACHE, ROOT, resample
from .retrieve import checksum

FIBERS = "https://huggingface.co/buckets/scrollprize/datasets/resolve/"
SERVER = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/"
LIST = Path(__file__).with_name("transfer_sources.json")
STORE = ROOT / "raw" / "modern"
EXAMPLES = CACHE / "modern"
DATASETS = {"PHerc0139": "20260102150214", "PHerc1451": "20260319101107"}


def get_bytes(url, p, exact=None):
    if not p.exists():
        p.parent.mkdir(exist_ok=True, parents=True)
        for retry in range(3):
            result = subprocess.run(
                [
                    "curl",
                    "-LsS",
                    "--proto",
                    "=https",
                    "--proto-redir",
                    "=https",
                    "--connect-timeout",
                    "10",
                    "--max-time",
                    "65",
                    "--max-filesize",
                    "10485760",
                    "--limit-rate",
                    "3M",
                    "-w",
                    "%{http_code}",
                    url,
                ],
                capture_output=True,
            )
            code = result.stdout[-3:]
            if code in (b"403", b"429"):
                raise PermissionError("source throttled or unavailable, stop")
            if code == b"404":
                raise FileNotFoundError("object missing")
            data = result.stdout[:-3]
            if not result.returncode and code == b"200" and (exact is None or len(data) == exact):
                tmp = p.with_suffix(p.suffix + ".part")
                tmp.write_bytes(data)
                tmp.replace(p)
                break
            if retry < 2:
                time.sleep(1.5 * (retry + 1))
            else:
                raise IOError("download failed, code " + repr(code))
    if exact is not None and p.stat().st_size != exact:
        raise ValueError("wrong file size")
    return p


def read_source(x):
    sample = x["id"].split("_")[0]
    vid = DATASETS[sample]
    if not re.fullmatch("spiral/" + sample + "/fibers/[A-Za-z0-9_-]+[.]json", x["fiber"]):
        raise ValueError("unsafe source")
    ct = sample + "/volumes/" + vid + "-2.399um-0.2m-78keV-masked.zarr"
    if ct != x["ct"]:
        raise ValueError("CT mismatch")
    json_path = get_bytes(FIBERS + x["fiber"], STORE / (x["id"] + ".json"), x["bytes"])
    obj = json.loads(json_path.read_bytes())
    if obj.get("type") != "vc3d_fiber" or obj.get("version") not in (3, 4):
        raise ValueError("fiber schema")
    if obj.get("vc_open_data_coordinate_space") != sample + "/" + vid + "@L0":
        raise ValueError("no matching L0 binding")
    if obj.get("vc_open_data_source_path") != SERVER + ct:
        raise ValueError("wrong CT source")
    if obj.get("vc_open_data_source_coordinate_scale_factor") != 1:
        raise ValueError("non-native scale")
    zarr = get_bytes(SERVER + ct + "/2/.zarray", STORE / sample / "2" / ".zarray")
    attrs = get_bytes(SERVER + ct + "/.zattrs", STORE / sample / ".zattrs")
    md = json.loads(zarr.read_bytes())
    dset = json.loads(attrs.read_bytes())["multiscales"][0]["datasets"][2]
    if (
        md["dtype"] != "|u1"
        or md["chunks"] != [128] * 3
        or md["compressor"] is not None
        or md["dimension_separator"] != "/"
    ):
        raise ValueError("unsupported storage")
    if dset["path"] != "2" or dset["coordinateTransformations"][0]["scale"] != [4.0, 4.0, 4.0]:
        raise ValueError("unexpected grid")
    p = np.array(obj["line_points"], np.float64)
    c = np.array([q["position"] for q in obj["control_points"]], np.float64)
    if len(c) < 2 or len(p) < 2 or not np.isfinite(p).all() or not np.isfinite(c).all():
        raise ValueError("missing path or controls")
    i, j = [np.linalg.norm(p - a, axis=1).argmin() for a in c[[0, -1]]]
    if i >= j:
        raise ValueError("control order")
    key = hashlib.sha256(x["fiber"].encode()).digest()
    q = p[i : j + 1, ::-1] / 4.0
    if key[0] & 1:
        q = q[::-1]
    q = resample(q)
    if len(q) < 129:
        raise ValueError("too short")
    loc = int.from_bytes(key[1:9], "little") % (len(q) - 128)
    q = q[loc : loc + 129]
    size = np.asarray(md["shape"])
    center = np.rint(q[32]).astype(int)
    origin = np.maximum(0, center - 112)
    stop = np.minimum(center + 113, size)
    if (q < origin).any() or (q >= stop).any():
        raise ValueError("outside crop")
    out = EXAMPLES / x["id"]
    out.mkdir(exist_ok=True, parents=True)
    truth = EXAMPLES / "withheld"
    truth.mkdir(exist_ok=True, parents=True)
    pieces = list(
        itertools.product(*(range(v // 128, (w - 1) // 128 + 1) for v, w in zip(origin, stop)))
    )
    spec = dict(
        id=x["id"],
        source_sha256=checksum(json_path),
        grid_sha256=checksum(zarr),
        origin=origin.tolist(),
        stop=stop.tolist(),
        center=center.tolist(),
        index=loc,
        annotation_level=0,
        level=2,
        pieces=[list(map(int, r)) for r in pieces],
    )
    (out / "spec.json").write_text(json.dumps(spec, indent=2), encoding="utf8")
    np.save(out / "seed.npy", (q[:33] - origin).astype(np.float32), allow_pickle=False)
    np.save(truth / (x["id"] + ".npy"), (q[32:97] - origin).astype(np.float32), allow_pickle=False)
    return spec


def read_chunks(x, spec):
    sample = x["id"].split("_")[0]
    origin = np.array(spec["origin"])
    stop = np.array(spec["stop"])

    def read(piece):
        k = "/".join(map(str, piece))
        f = get_bytes(SERVER + x["ct"] + "/2/" + k, STORE / sample / "2" / k, 128**3)
        return piece, f, checksum(f)

    table = {}
    crop = np.zeros(stop - origin, dtype=np.uint8)
    with concurrent.futures.ThreadPoolExecutor(2) as pool:
        for piece, f, h in pool.map(read, spec["pieces"]):
            pos = np.asarray(piece) * 128
            lo = np.maximum(pos, origin)
            hi = np.minimum(pos + 128, stop)
            roi = lambda o: tuple(slice(a, b) for a, b in zip(lo - o, hi - o))
            crop[roi(origin)] = np.fromfile(f, dtype=np.uint8).reshape(128, 128, 128)[roi(pos)]
            table["/".join(map(str, piece))] = h
    out = EXAMPLES / x["id"]
    (out / "chunks.json").write_text(json.dumps(table, indent=2), encoding="utf8")
    f = out / "ct.npy"
    np.save(f, crop, allow_pickle=False)
    return checksum(f)


def acquire(mode="all"):
    rows = json.loads(LIST.read_text(encoding="utf8"))
    EXAMPLES.mkdir(exist_ok=True, parents=True)
    prepared = []
    for x in rows:
        try:
            spec = read_source(x)
            prepared.append((x, spec))
        except PermissionError:
            raise
        except (OSError, ValueError, KeyError) as e:
            print(x["id"], "excluded", str(e)[:90], flush=True)
    print("prepared", len(prepared), "of", len(rows), flush=True)
    if mode == "list":
        return
    hashes = {}
    summary = {}
    for x, spec in prepared:
        out = EXAMPLES / x["id"]
        try:
            h = read_chunks(x, spec)
            hashes[x["id"]] = h
            summary[x["id"]] = dict(
                ct=h,
                seed=checksum(out / "seed.npy"),
                spec=checksum(out / "spec.json"),
                chunks=checksum(out / "chunks.json"),
                reference=checksum(EXAMPLES / "withheld" / (x["id"] + ".npy")),
            )
            print(x["id"], len(spec["pieces"]), h[:10], flush=True)
        except PermissionError:
            raise
        except OSError as e:
            print(x["id"], "source unavailable", str(e)[:80], flush=True)
    f = EXAMPLES / "manifest.json"
    f.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf8")
    print("complete", len(hashes), "of", len(rows), flush=True)


if __name__ == "__main__":
    acquire(sys.argv[1] if len(sys.argv) > 1 else "all")
