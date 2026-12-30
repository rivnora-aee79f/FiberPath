"""Small offline tests. No network, GPU, datasets or checkpoints needed."""

from __future__ import annotations
import numpy as np
import pytest
from fiberpath import formats
from fiberpath.geometry import straight, evaluate_path, path_length
from fiberpath.data import clip_trace, read_path
from fiberpath.candidates import make_tips, candidates, align_features
from fiberpath.join import Policy, assemble, mutual, Components, Barrier
from fiberpath.session import encode_plan, apply_votes, new_folder
from fiberpath.link_truth import AnchorIndex


def line(a, b, y=20.0, z=10.0):
    x = np.linspace(a, b, abs(b - a) + 1)
    return np.stack((x, 0.0 * x + y, 0.0 * x + z), axis=1)


def trace(p, family=1, gaps=()):
    return dict(points=p, family=family, gaps=list(gaps))


def test_fiber_geometry_only():
    grid = formats.Grid((101.0, 200.0, 303.0), 4.0, "demo")
    source = formats.wire(line(10, 90), grid, family=0, pins=(8, 32))
    source["control_points"] = source["control_points"][1:-1]
    source.update(author="private", filename="internal", notes="confidential")
    rec = formats.read_fiber(source, grid)
    np.testing.assert_allclose(rec["points"], line(18, 42))
    assert rec["family"] == 0
    out = formats.wire(rec["points"], grid, rec["family"])
    assert "author" not in out and "filename" not in out and "notes" not in out
    assert np.array_equal(grid.local(out["line_points"]), rec["points"])
    assert out["uuid"] == formats.wire(rec["points"], grid, 0)["uuid"]


def test_reject_ambiguous_space():
    obj = formats.wire(line(0, 40), formats.Grid(volume_id="A"))
    with pytest.raises(ValueError, match="disagree"):
        formats.read_fiber(obj, formats.Grid(volume_id="B"))
    obj["branches"] = [{"id": "x"}]
    with pytest.raises(ValueError, match="Branched"):
        formats.read_fiber(obj, require_unbranched=True)
    obj["coordinates"]["scale_factor"] = 2
    with pytest.raises(ValueError):
        formats.read_fiber(obj)


def test_json_validation():
    with pytest.raises(ValueError):
        formats.checked_line([[1, 2, 3], [1, np.inf, 3]])
    with pytest.raises(ValueError):
        formats.checked_line([[1, 2, 3], [1, 2, 3]])
    np.testing.assert_array_equal(
        formats.checked_line([[0, 0, 0], [0, 0, 0], [1, 2, 3]]), [[0, 0, 0], [1, 2, 3]]
    )
    with pytest.raises(ValueError):
        formats.seed_from(line(2, 30))
    assert not formats.inside([[0, 1, 32]], (32, 32, 32))


def test_roi_axes_and_window(tmp_path):
    source = tmp_path / "volume.npy"
    v = np.arange(10 * 14 * 18, dtype=np.float32).reshape(10, 14, 18)
    np.save(source, v)
    with pytest.raises(ValueError, match="window"):
        formats.load_zone(source)
    w, g = formats.load_zone(
        source,
        offset=(5, 3, 1),
        size=(10, 9, 7),
        scale=2,
        origin=(10.0, 20.0, 30.0),
        window=(0.0, 255.0),
    )
    assert w.shape == (7, 9, 10)
    assert w[0, 0, 0] == np.uint8(np.clip(v[1, 3, 5], 0, 255))
    assert g.origin == (20.0, 26.0, 32.0)
    assert np.array_equal(g.native([1.0, 3.0, 5.0]), [22.0, 32.0, 42.0])
    with pytest.raises(ValueError):
        formats.load_zone(source, size=(19, 10, 10))


def test_tiff(tmp_path):
    a = np.arange(8 * 9 * 11, dtype=np.uint8).reshape(8, 9, 11)
    path = tmp_path / "patch.tif"
    import tifffile

    tifffile.imwrite(path, a, photometric="minisblack")
    b, grid = formats.load_zone(path)
    np.testing.assert_array_equal(a, b)
    assert grid.scale == 1


def test_local_omezarr(tmp_path):
    zarr = pytest.importorskip("zarr")
    g = zarr.open_group(str(tmp_path / "ct.zarr"), mode="w")
    g.attrs["multiscales"] = [
        dict(
            axes=[dict(name=q) for q in "zyx"],
            datasets=[
                dict(
                    path=str(k),
                    coordinateTransformations=[dict(type="scale", scale=[2**k] * 3)],
                )
                for k in (0, 1)
            ],
        )
    ]
    for k in [0, 1]:
        shape = (20 // (k + 1), 30 // (k + 1), 40 // (k + 1))
        g.create_dataset(
            str(k), shape=shape, dtype="u1", chunks=(5, 5, 5), fill_value=5
        )
    b, grid = formats.load_zone(
        tmp_path / "ct.zarr", level=1, offset=(1, 2, 3), size=(4, 5, 6)
    )
    assert b.shape == (6, 5, 4) and np.all(b == 5)
    assert grid.scale == 2 and grid.origin == (2.0, 4.0, 6.0)


def test_crop_never_reconnects_disconnected_visits():
    v = np.array([[-4, 1, 1], [5, 1, 1], [25, 1, 1], [25, 3, 1], [4, 3, 1]], float)
    got = clip_trace(v, 10)
    np.testing.assert_allclose(got, [[0, 1, 1], [5, 1, 1], [9, 1, 1]])
    assert clip_trace(v + 50, 10) is None


def test_graph_longest_chain_and_rejections():
    points = {
        0: np.array([0.0, 0.0, 0.0]),
        1: np.array([2.0, 0.0, 0.0]),
        2: np.array([5.0, 0.0, 0.0]),
        3: np.array([2.0, 1.0, 0.0]),
    }
    path, n = read_path(points, [(0, 1), (1, 2), (1, 3)])
    assert n == 1 and np.allclose(path_length(path)[-1], 5.0)
    assert read_path(points, [(0, 1), (2, 1)])[0] is None
    assert read_path(points, [(0, 1), (2, 1), (0, 2)])[0] is None


def test_seed_direction_and_thresholds():
    x = formats.seed_from(line(0, 63))
    assert np.array_equal(x, line(31, 63))
    np.testing.assert_array_equal(formats.seed_from(line(0, 63), True), line(32, 0))
    p, _ = straight(None, x[None], 64)
    np.testing.assert_allclose(p[0], line(63, 127), atol=1e-5)
    assert evaluate_path(p[0], line(63, 127, y=24.0))["ok"] == 1
    assert evaluate_path(p[0], line(63, 127, y=24.01))["ok"] == 0
    early = p[0].copy()
    early[-1] = np.nan
    assert evaluate_path(early, p[0])["ok"] == 0


def test_pairs_mutual_never_tie():
    pairs = np.array([[0, 1], [0, 2], [3, 4]])
    ok, m = mutual(pairs, np.array([2.0, 2.0, 2.0]), 5)
    assert list(ok) == [False, False, True]
    assert (m[:2] == 0.0).all() and np.isinf(m[-1])


def test_compatible_endpoints_and_measured_support():
    a = trace(line(5, 39))
    b = trace(line(90, 50))
    tips = make_tips([a, b])
    pairs = candidates(tips)
    assert len(pairs) == 1
    np.testing.assert_allclose(align_features(tips, pairs)["gap"], 11.0)
    c = trace(line(90, 50), family=0)
    assert not len(candidates(make_tips([a, c])))
    g = trace(line(5, 39), gaps=[[20, 24]])
    t = make_tips([g, b], min_length=12)
    assert len(t.owner[t.owner == 0]) == 1
    np.testing.assert_allclose(t.history[0, -1], g["points"][0])


def test_barrier_and_cycles():
    f = Barrier([trace(line(0, 40))], 1.5)
    assert f.blocked(line(15, 25, y=19), 1)
    assert not f.blocked(line(15, 25, y=19), 0)
    d = Components(3)
    d.combine(0, 1)
    d.combine(2, 0)
    with pytest.raises(ValueError):
        d.combine(2, 1)


def test_empty_candidate_set():
    from fiberpath.repair import process

    a = trace(line(0, 40))
    out, info = process([a], None, None, Policy())
    assert len(out) == 1 and len(info["pairs"]) == len(info["links"]) == 0
    np.testing.assert_array_equal(out[0]["points"], a["points"])


def test_reversal_preserves_gap_positions():
    seg = [trace(line(5, 20)), trace(line(50, 30), gaps=[[1, 3]]), trace(line(60, 90))]
    links = [(11, (0, 1), (1, 1), line(20, 30)), (27, (1, 0), (2, 0), line(50, 60))]
    result = assemble(seg, links)
    assert len(result) == 1
    item = result[0]
    np.testing.assert_allclose(item["points"], line(5, 90))
    ends = [[int(item["points"][k, 0]) for k in e] for e in item["gaps"]]
    assert ends == [[20, 30], [47, 49], [50, 60]]
    with pytest.raises(ValueError):
        assemble(seg, links + [links[0]])
    with pytest.raises(ValueError):
        assemble(seg, links + [(8, (2, 1), (0, 0), line(90, 5))])


def test_explicit_review_does_not_accept_missing_links(tmp_path):
    src = tmp_path / "session"
    src.mkdir()
    seg = [trace(line(5, 20)), trace(line(50, 30)), trace(line(60, 90))]
    edges = [(11, (0, 1), (1, 1), line(20, 30)), (27, (1, 0), (2, 0), line(50, 60))]
    label, payload = encode_plan(formats.Grid(), seg, edges)
    (src / "plan.json").write_bytes(payload)
    formats.dump_json(src / "summary.json", {"plan": label})
    path = tmp_path / "selection.json"
    formats.dump_json(path, {"plan": label, "approve": [12]})
    with new_folder(tmp_path / "first") as dest:
        assert apply_votes(src, path, dest)["exported"] == 1
    out = formats.load_fibers(tmp_path / "first" / "proposals")
    np.testing.assert_allclose(out[0]["points"], line(5, 50))
    for choice in (
        {"plan": label, "approve": [200]},
        {"plan": "other", "approve": [12]},
        {"plan": label, "approve": [12, 12]},
    ):
        formats.dump_json(path, choice)
        with pytest.raises(ValueError):
            with new_folder(tmp_path / "second") as dest:
                apply_votes(src, path, dest)
        assert not (tmp_path / "second").exists()
    with pytest.raises(FileExistsError):
        with new_folder(tmp_path / "first"):
            pass


def test_unknown_is_not_success():
    from scipy.spatial import cKDTree

    idx = AnchorIndex.__new__(AnchorIndex)
    idx.traces = {9: line(0, 100)}
    idx.idx = np.full(101, 9)
    idx.pos = np.arange(101)
    idx.tree = cKDTree(idx.traces[9])
    m = idx.pair(line(20, 5), line(50, 62), line(20, 50))
    assert m["supported"] == 1
    assert idx.pair(line(20, 18), line(50, 62), line(20, 50))["kind"] == "unknown"
    assert idx.pair(line(20, 5), line(50, 62), line(20, 50, y=26.0))["supported"] == 0


def test_registered_reference_is_explicit():
    from fiberpath.store import to_reference

    src = formats.wire(line(10, 50), formats.Grid(volume_id="native"))
    alt = to_reference(src, "native", "target", 4.0)
    assert alt["coordinates"] == {"volume_uuid": "target", "scale_factor": 4.0}
    assert src["coordinates"]["volume_uuid"] == "native"
    assert alt["uuid"] != src["uuid"]
    assert alt["line_points"] == src["line_points"]
    assert to_reference(src, "native", "target", 4.0) == alt
    assert to_reference(src, "native", "native", 1.0) == src
    with pytest.raises(ValueError):
        to_reference(src, "other", "target", 4.0)
    with pytest.raises(ValueError):
        to_reference(src, "native", "native", 4.0)
