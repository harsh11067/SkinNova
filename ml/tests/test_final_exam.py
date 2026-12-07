"""V7-FINAL final exam: the gates (once, confirm, judged files) and the scoring on synthetic photos; india_test is never read here."""
import json

import numpy as np
import pandas as pd
import pytest

from ml.eval import final_exam as fe


def _cc():
    return {"classes": ["a", "b", "c", "d"], "group": {"a": "g1", "b": "g1", "c": "g2", "d": "g2"}}


def _champ(n=40, seed=0):
    r = np.random.default_rng(seed); y = r.choice(list("abcd"), n); P = r.dirichlet(np.ones(4), n)
    d = pd.DataFrame(P, columns=[f"p_{c}" for c in "abcd"]); d["y"] = y; d["case_id"] = [f"p{i // 2}" for i in range(n)]; d["tone"] = ["fitz_3", "fitz_5_6"] * (n // 2); d["img"] = [f"i{i}.jpg" for i in range(n)]
    return d


def test_needs_confirm_once(monkeypatch, tmp_path):
    monkeypatch.setattr(fe, "REPORT", tmp_path / "final_exam.json")
    with pytest.raises(SystemExit, match="once"): fe.main(["--ladder", "x.json", "--file", "m=x"])


def test_refuses_a_second_run(monkeypatch, tmp_path):
    r = tmp_path / "final_exam.json"; r.write_text("{}"); monkeypatch.setattr(fe, "REPORT", r)
    with pytest.raises(SystemExit, match="exists"): fe.main(["--ladder", "x.json", "--file", "m=x", "--confirm-once"])


def test_files_must_be_the_judged_pack(monkeypatch, tmp_path):
    monkeypatch.setattr(fe, "REPORT", tmp_path / "final_exam.json"); lad = tmp_path / "l.json"
    lad.write_text(json.dumps({"members": ["dinov2b", "medsiglip"], "temperature": {}, "files_sha256": {}}))
    with pytest.raises(ValueError, match="judged pack"): fe.main(["--ladder", str(lad), "--file", "dinov2b=x", "--confirm-once"])
    assert not (tmp_path / "final_exam.json").exists()


def test_a_file_other_than_the_judged_one_is_refused(tmp_path):
    f = tmp_path / "m.tflite"; f.write_bytes(b"not the judged file")
    with pytest.raises(ValueError, match="not the judged file"): fe.predict("m", f, "0" * 64, ["a.jpg"])


def test_score_perfect_pack_meets_the_goal_and_champion_untouched():
    c = _champ(); before = c.copy(); P = np.eye(4)[[ "abcd".index(k) for k in c.y]] * 0.97 + 0.0075
    s = fe.score(c, P, _cc())
    assert s["pack_top3"] == 1.0 and s["goal_met"] is True and s["pack"]["leaf_top1"]["value"] == 1.0
    assert s["n"] == 40 and s["patients"] == 20 and set(s["top3_by_tone"]) == {"fitz_3", "fitz_5_6"}
    lo, hi = s["pack_minus_v4b0_top3"]["ci95"]; assert lo <= s["pack_minus_v4b0_top3"]["gain"] <= hi
    pd.testing.assert_frame_equal(c, before)


@pytest.mark.parametrize("hits,met", [(41, True), (40, False)])
def test_goal_boundary_is_inclusive(hits, met):
    """41/50 = 0.82 exactly meets the goal; 40/50 does not. A miss = the truth ranked last of 4 (outside the top 3)."""
    c = _champ(50); y = np.array(["abcd".index(k) for k in c.y]); P = np.full((50, 4), 0.01)
    for i in range(50):
        if i < hits: P[i, y[i]] = 0.97
        else: P[i, (y[i] + 1) % 4] = 0.97; P[i, y[i]] = 0.0
    s = fe.score(c, P / P.sum(1, keepdims=True), _cc())
    assert s["pack_top3"] == pytest.approx(hits / 50) and s["goal_met"] is met


def test_score_refuses_mismatched_rows():
    with pytest.raises(ValueError): fe.score(_champ(), np.full((3, 4), 0.25), _cc())
