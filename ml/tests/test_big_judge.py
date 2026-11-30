import pickle
import zipfile

import numpy as np
import pytest

from ml.eval import big_judge as bj


def test_blend_is_the_mean_and_refuses_other_photos():
    a, b = np.array([[.8, .2]]), np.array([[.4, .6]]); i, p = bj.blend([(["x"], a), (["x"], b)]); assert i == ["x"] and np.allclose(p, [[.6, .4]])
    with pytest.raises(ValueError): bj.blend([(["x"], a), (["y"], b)])
    with pytest.raises(ValueError): bj.blend([(["x", "y"], np.vstack([a, a])), (["y", "x"], np.vstack([b, b]))])


def test_tempering_probabilities_equals_tempering_logits():
    L = np.random.default_rng(0).normal(size=(50, 7)) * 3; sm = lambda x: np.exp(x - x.max(1, keepdims=True)) / np.exp(x - x.max(1, keepdims=True)).sum(1, keepdims=True)
    for t in (0.5, 1.0, 2.3): assert np.allclose(bj.temper(sm(L), t), sm(L / t), atol=1e-9)
    assert np.allclose(bj.temper(sm(L), 1.7).sum(1), 1)


def test_fitted_temperature_recovers_an_overconfident_model():
    r = np.random.default_rng(1); L = r.normal(size=(4000, 5)); sm = lambda x: np.exp(x) / np.exp(x).sum(1, keepdims=True); y = np.array([r.choice(5, p=p) for p in sm(L)])
    assert abs(bj.fit_T(sm(L * 2), y) - 2) < 0.15


@pytest.mark.parametrize("d,want", [({}, None), (None, None), ({"p90_s": 9, "peak_mb": 900}, None), ({"p90_s": 9, "peak_mb": 900, "n": 19}, None), ({"p90_s": 9, "n": 20}, None),
                                    ({"p90_s": 14, "peak_mb": 1228.8, "n": 20}, True), ({"p90_s": 14.01, "peak_mb": 900, "n": 20}, False), ({"p90_s": 9, "peak_mb": 1300, "n": 20}, False)])
def test_the_device_item_needs_twenty_runs_and_both_limits(d, want): assert bj.device_ok(d) is want


def test_an_unmeasured_item_never_passes():
    assert bj.final({"a": True, "b": True}, True) is True
    assert not bj.final({"a": True, "b": None}, True) and not bj.final({"a": True, "b": False}, True) and not bj.final({"a": True}, None) and not bj.final({"a": True}, False) and not bj.final({}, True)


def test_a_partial_prediction_file_is_refused(tmp_path, monkeypatch):
    (tmp_path / "data/splits/v4").mkdir(parents=True); (tmp_path / "data/splits/v4/val.csv").write_text("img\na\nb\n"); o = tmp_path / "o"; o.mkdir(); monkeypatch.setattr(bj, "D", tmp_path); monkeypatch.setattr(bj, "OUT", o)
    s = lambda im: np.savez(o / "monet_val.npz", img=np.array(im), P=np.ones((len(im), 2)) / 2, sha256=np.array("h"))
    s(["a"]); pytest.raises(ValueError, bj.load_model, "monet", ("val",)); s(["b", "a"]); pytest.raises(ValueError, bj.load_model, "monet", ("val",))
    s(["a", "b"]); d, h = bj.load_model("monet", ("val",)); assert h == "h" and d["val"][1].shape == (2, 2)
    pytest.raises(FileNotFoundError, bj.load_model, "dinov2b", ("val",))


def test_no_test_set_can_be_named(): assert not any("test" in s for s in bj.SETS)


def test_names_are_read_without_running_code(tmp_path):
    f = tmp_path / "a.npz"; np.savez(f, img=np.array(["p/1.jpg", "p/2.jpg"], dtype=object)); assert bj.read_names(zipfile.ZipFile(f), "img") == ["p/1.jpg", "p/2.jpg"]

    class Bad:
        def __reduce__(self): return (print, ("ran",))
    g = tmp_path / "b.npz"; np.savez(g, img=np.array([Bad()], dtype=object)); pytest.raises(pickle.UnpicklingError, bj.read_names, zipfile.ZipFile(g), "img")


@pytest.mark.parametrize("args,mb,want", [([], 4000, False), ([], 1499, True), ([".venv/bin/python -u -m ml.cv.train_v4 --tag x"], 4000, True), (["/x/.venv/bin/python -u -m ml.cv.teacher_logits --tag x"], 4000, True),
                                          (["bash -c grep -m ml.cv.train_v4"], 4000, False), (["/x/.venv-export/bin/python -u -m ml.eval.big_judge predict"], 4000, False)])
def test_the_predictor_gives_way_to_training_and_to_low_memory(args, mb, want): assert bj.busy(args, mb) is want
