import numpy as np
import pytest
from fiberpath.session import new_folder
from fiberpath.review import view, gallery


def case():
    x = np.arange(5.0, 80.0)
    p = np.stack([x, 18 + np.sin(x / 13.0), 22 + 0.04 * x], axis=-1)
    return dict(
        index=1,
        left=p[:21],
        link=p[20:55],
        right=p[54:][::-1],
        score=1.2,
        length=34.0,
        status="proposed",
    )


def test_review_local(tmp_path):
    ct = np.random.default_rng(7).integers(0, 256, size=(44, 49, 88), dtype=np.uint8)
    card = case()
    row = view(ct, card)
    assert row["w"] > row["h"] and row["slices"].startswith("data:image/png;base64,")
    gallery(tmp_path, ct, [card], "a" * 64, 2)
    html = (tmp_path / "review.html").read_text(encoding="utf8")
    assert "/*CASE_DATA*/null" not in html
    assert not any(
        x in html for x in ("https://", "http://", "fetch(", "XMLHttpRequest")
    )
    assert "default-src" in html


def test_transaction_on_failure(tmp_path):
    path = tmp_path / "outputs"
    with pytest.raises(RuntimeError):
        with new_folder(path) as output:
            (output / "first").write_text("test")
            raise RuntimeError("partial write")
    assert not path.exists()
    with new_folder(path) as output:
        (output / "result").write_text("complete")
    assert (path / "result").read_text() == "complete"


def test_uncertainty_rule():
    from fiberpath.follow import certainty

    d = np.zeros((4, 64, 4), dtype=float)
    d[:, :, 1] = 6.0
    d[:, :, 2] = 8.0
    d[:2, -20:, 1] = 10.0
    np.testing.assert_allclose(certainty(d), [-12.0, -12.0, -8.0, -8.0])


def test_safe_model_and_path_geometry(tmp_path):
    from fiberpath.net import Follower
    from fiberpath.follow import setup, extend, make_ct, restore
    from safetensors.torch import save_file
    import torch

    setup("cpu")
    torch.manual_seed(7)
    m = Follower(8).eval()
    f = tmp_path / "mock.safetensors"
    save_file(m.state_dict(), str(f), metadata={"width": "8"})
    m = restore(f, "cpu")
    v = make_ct(np.full((60, 60, 80), 100, dtype=np.uint8), "cpu")
    a = np.stack([np.full(33, 20.0), np.full(33, 24.0), np.arange(5.0, 38.0)], axis=1)
    p, d = extend(m, v, a[None], lead=13, rot=2)
    assert p.shape == (1, 14, 3) and d.shape == (1, 13, 4)
    np.testing.assert_allclose(p[0, 0], a[-1])
    np.testing.assert_allclose(
        np.linalg.norm(np.diff(p, axis=1), axis=2), 1.0, atol=1e-5
    )
    with pytest.raises(ValueError):
        extend(m, v, a[:-1][None])
    with pytest.raises(ValueError):
        extend(m, v, a[None], hop=0)


def test_no_input_is_overwritten(tmp_path):
    from fiberpath.store import publish_locally

    target = tmp_path / "exists.vcobj"
    target.write_bytes(b"original")
    with pytest.raises(FileExistsError):
        publish_locally(tmp_path, target)
    assert target.read_bytes() == b"original"


def test_cli_weights_and_demo(tmp_path):
    from pathlib import Path

    base = Path(__file__).resolve().parents[1]
    path = base / "weights" / "scroll1.safetensors"
    if not path.exists():
        pytest.skip("release assets not present")
    from fiberpath.__main__ import parser, run
    from fiberpath.session import load_plan

    out = tmp_path / "offline"
    record = run(parser().parse_args(["demo", "--device", "cpu", "-o", str(out)]))
    key, grid, src, links = load_plan(out)
    assert record["proposed"] == len(links) > 0
    assert list((out / "proposals").glob("*.json")) and (out / "review.html").is_file()
    assert key == record["plan"]
    import json
    from fiberpath.formats import load_fibers

    two = tmp_path / "without_viewer"
    other = run(
        parser().parse_args(
            ["demo", "--device", "cpu", "--review", "0", "-o", str(two)]
        )
    )
    assert key == other["plan"]
    assert (out / "candidates.csv").read_bytes() == (
        two / "candidates.csv"
    ).read_bytes()
    assert not (two / "review.html").exists()
    text = (out / "review.html").read_text(encoding="utf8")
    data = json.loads(text.split("const data=", 1)[1].split(";\n", 1)[0])
    assert data["plan"] == key and data["total"] == record["proposed"]
    for item in data["cases"]:
        assert item["forward"] and item["backward"] and len(item["fragments"]) == 2
        assert item["arm_miss"] >= 0 and item["mean_miss"] >= 0
        assert np.allclose(item["forward"][0], item["left"][-1], atol=0.001)
        assert np.allclose(item["backward"][0], item["right"][-1], atol=0.001)
    choice = tmp_path / "choice.json"
    chosen = data["cases"][0]["index"]
    choice.write_text(json.dumps({"plan": key, "approve": [chosen]}), encoding="utf8")
    keep = tmp_path / "selected"
    meta = run(parser().parse_args(["approve", str(out), str(choice), "-o", str(keep)]))
    assert meta["approved"] == [chosen] and meta["exported"] == 1
    checked = load_fibers(keep / "proposals", grid)
    assert len(checked) == 1
    assert all(np.isfinite(checked[0]["points"].ravel()))


def test_no_observed_tips(tmp_path):
    from fiberpath.session import inspectable
    from fiberpath.profiles import COMMON

    src = [dict(points=np.array([[1, 0, 0], [3, 0, 0]]), family=-1, gaps=[])]
    chains, audit = inspectable(src, None, None, COMMON)
    assert not audit["links"] and len(audit["pairs"]) == 0
    np.testing.assert_array_equal(chains[0]["points"], src[0]["points"])


def test_prevent_unscored_alternative():
    from fiberpath.session import evidence

    plan = dict(
        pairs=np.array([[0, 1]]),
        features={"arc": [13.5]},
        pred=np.zeros((2, 25, 3)),
        budget=np.array([24, 24]),
    )
    with pytest.raises(ValueError, match="unpredicted"):
        evidence(plan, 0)
