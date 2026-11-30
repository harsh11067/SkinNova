import json
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from ml.eval import scorecard as sc
from ml.common.paths import REPO

C = {"classes": ["tinea", "eczema", "suspicious_lesion", "other_skin"], "group": {"tinea": "fungal", "eczema": "ecz", "suspicious_lesion": "growths", "other_skin": "other"}}


def frame(n=400, acc=0.6, seed=0, cases=200, tone=None):
    r = np.random.default_rng(seed); y = r.integers(0, 4, n); P = r.random((n, 4)) * 0.3; hit = r.random(n) < acc
    P[np.arange(n), np.where(hit, y, (y + 1) % 4)] += 1.0; P /= P.sum(1, keepdims=True)
    d = pd.DataFrame(P, columns=[f"p_{k}" for k in C["classes"]]); d["y"] = [C["classes"][k] for k in y]; d["case_id"] = [f"c{k % cases}" for k in range(n)]
    d["tone"] = tone if tone is not None else np.where(np.arange(n) % 2, "fitz_3", "fitz_5_6"); d["source"] = "x"
    return d


def L(**k): return sc.load(frame(**k), C)


def test_perfect_model():
    r = sc.score(L(acc=1.1)); assert r["leaf_top1"]["value"] == r["group_top1"]["value"] == r["risk_coverage_leaf"]["acc_at_90"] == 1.0
    assert r["suspicious"]["recall_p15"] == 1.0 and r["confusions"] == []


def test_matches_hand_count_and_ci_contains_point():
    d = frame(acc=0.5); r = sc.score(sc.load(d, C)); P = d[[f"p_{k}" for k in C["classes"]]].values; y = [C["classes"].index(k) for k in d.y]
    assert r["leaf_top1"]["value"] == pytest.approx(np.mean(P.argmax(1) == y)); lo, hi = r["leaf_top1"]["ci95"]; assert lo <= r["leaf_top1"]["value"] <= hi
    assert r["nll"]["value"] == pytest.approx(-np.log(P[range(len(y)), y]).mean())


def test_ci_is_by_patient_not_by_photo():
    v = np.repeat(np.random.default_rng(0).random(20) < .5, 20).astype(float); w = lambda c: np.diff(sc.ci(v, c)["ci95"])[0]
    assert w(np.repeat(np.arange(20), 20)) > 3 * w(np.arange(400))          # 20 photos of one patient are not 20 independent facts


def test_group_is_sum_of_leaves():
    c = {"classes": ["a1", "a2", "b"], "group": {"a1": "a", "a2": "a", "b": "b"}}
    d = pd.DataFrame({"p_a1": [.3] * 12, "p_a2": [.3] * 12, "p_b": [.4] * 12, "y": ["a1"] * 12, "case_id": range(12)}); r = sc.score(sc.load(d, c))
    assert r["leaf_top1"]["value"] == 0 and r["group_top1"]["value"] == 1


def test_bad_probabilities_and_labels_are_refused():
    d = frame(n=20); d.loc[0, "p_tinea"] += .5
    with pytest.raises(ValueError): sc.load(d, C)
    d = frame(n=20); d.loc[0, "y"] = "measles"
    with pytest.raises(ValueError): sc.load(d, C)
    d = frame(n=20); d.loc[0, "p_tinea"] = np.nan
    with pytest.raises(ValueError): sc.load(d, C)


def test_small_cells_and_ids_never_leave():
    d = frame(n=40, tone=["fitz_5_6"] * 9 + ["fitz_3"] * 31); r = sc.score(sc.load(d, C)); assert "fitz_5_6" not in r["by_tone"] and "fitz_3" in r["by_tone"]
    assert all(v["n"] >= 10 for v in r["per_class"].values()) and "c17" not in json.dumps(r)


def test_threshold_picker():
    conf = np.r_[np.full(60, .9), np.full(60, .5), np.full(60, .2)]; ok = np.r_[np.ones(60), np.ones(45), np.zeros(15), np.zeros(60)]
    assert sc.pick_t(conf, ok) == .5                     # 105/120 = 87.5 %
    assert sc.pick_t(conf, ok * 0) is None
    assert sc.pick_t(conf[:49], ok[:49]) is None         # fewer than 50 committed
    assert sc.pick_t(np.full(100, .7), np.r_[np.ones(80), np.zeros(20)]) is None   # ties are not split


def test_selective_modes_partition_and_off_mode():
    r = sc.score(L(acc=0.9, n=800), do_select=True)["selective"]["cross_fitted"]; assert r["leaf_share"] + r["group_share"] + r["cant_tell_share"] == pytest.approx(1)
    s = sc.score(L(acc=0.2, n=800), do_select=True)["selective"]; assert s["t_leaf"] is None and s["in_sample_optimistic"]["cant_tell_share"] == 1


def test_test_set_applies_thresholds_and_never_chooses():
    r = sc.score(L(), thresholds={"t_leaf": .99, "t_group": None})["selective"]; assert r["t_leaf"] == .99 and "cross_fitted" not in r and "applied" in r


def sets(**k): return {s: L(**k) for s in ("india_val", "val")}


OK = dict(fixtures_under_triage=0, parity_ok=True, latency_ok=True)


def test_ladder_same_model_does_not_replace():
    r = sc.ladder(sets(), sets(), **OK); assert not r["items"]["1_accuracy"] and not r["replace_champion"]


def worse(d, rows):
    d = d.copy(); q = [f"p_{k}" for k in C["classes"]]
    for i in rows:
        y = C["classes"].index(d.y[i]); p = np.full(4, .33); p[y] = .01; d.loc[i, q] = p / p.sum()
    return d


def test_ladder_gain_and_every_single_veto():
    d = frame(acc=1.1, tone=["fitz_3" if k % 2 else "fitz_5_6" for k in range(400)]); bad = worse(d, range(0, 40)); ld = lambda x: sc.load(x, C)
    old = {"india_val": ld(bad), "val": ld(d)}; new = {"india_val": ld(d), "val": ld(d)}
    r = sc.ladder(old, new, **OK); assert r["replace_champion"], r; assert r["india_val_top3"]["gain"] == pytest.approx(.1) and r["india_val_top3"]["p_gain_gt_0"] > .99
    for k in ({"fixtures_under_triage": 1}, {"parity_ok": False}, {"latency_ok": False}, {"fixtures_under_triage": None}, {"parity_ok": None}):
        assert not sc.ladder(old, new, **{**OK, **k})["replace_champion"], k         # not measured is never a pass
    assert not sc.ladder(old, {**new, "val": ld(worse(d, range(0, 5)))}, **OK)["items"]["4_continuity"]
    sus = [i for i in range(400) if d.y[i] == "suspicious_lesion"][:2]
    r = sc.ladder(old, {**new, "val": ld(worse(d, sus))}, **OK); assert r["items"]["2_safety"] is False and r["suspicious_newly_missed"] == 2
    dark = [i for i in range(0, 80, 2)]; r = sc.ladder({**old, "india_val": ld(worse(d, range(0, 100)))}, {**new, "india_val": ld(worse(d, dark))}, **OK)
    assert r["items"]["1_accuracy"] and r["items"]["3_tone"] is False and not r["replace_champion"]


def test_ladder_small_loss_needs_group_or_selective_gain():
    d = frame(acc=1.1, n=1000, cases=500); ld = lambda x: sc.load(x, C); o = {"india_val": ld(d), "val": ld(d)}
    r = sc.ladder(o, {"india_val": ld(worse(d, range(2))), "val": ld(d)}, **OK); assert -0.003 < r["india_val_top3"]["gain"] < 0 and not r["items"]["1_accuracy"]


def test_ladder_refuses_different_rows():
    with pytest.raises(ValueError): sc.ladder(sets(), sets(seed=1), **OK)


def test_runs_standalone_without_our_package(tmp_path):
    """A partner has the one file, numpy and pandas: no torch, no ml package, run from another folder."""
    (tmp_path / "scorecard.py").write_text((REPO / "ml/eval/scorecard.py").read_text()); frame().to_csv(tmp_path / "p.csv", index=False); (tmp_path / "c.json").write_text(json.dumps(C))
    code = "import sys\nfor m in ('torch','timm','ml'): sys.modules[m]=None\nimport runpy; sys.argv=['s','score','p.csv','c.json','o.json','--select']; runpy.run_path('scorecard.py', run_name='__main__')"
    q = subprocess.run([sys.executable, "-c", code], cwd=tmp_path, capture_output=True, text=True, env={"PATH": "/usr/bin"}); assert q.returncode == 0, q.stderr[-500:]
    assert json.loads((tmp_path / "o.json").read_text())["n"] == 400


def test_cross_fit_commits_and_never_scores_a_patient_with_its_own_threshold():
    s = sc.score(L(acc=.95, n=800), do_select=True)["selective"]["cross_fitted"]; assert s["leaf_share"] > .5 and s["leaf_acc"] > .8
    l = L(acc=.8, n=800, cases=40); seen = []; orig = sc.pick_t
    sc.pick_t = lambda c, o, *a: (seen.append(len(c)), orig(c, o, *a))[1]
    try: sc.select(l)
    finally: sc.pick_t = orig
    leaf_calls = [n for n in seen if n % 20 == 0 and n < 800]; assert len(leaf_calls) >= 5      # 40 patients × 20 photos: every fit uses whole patients


def test_tone_rule_is_signed_as_written():
    """rules.md V5-tone: gap = FST III minus V-VI. A model that gets better on dark skin passes; one that gets worse there fails."""
    d = frame(acc=1.1, tone=["fitz_3" if k % 2 else "fitz_5_6" for k in range(400)]); ld = lambda x: sc.load(x, C); dark, light = list(range(0, 80, 2)), list(range(1, 81, 2)); base = {"india_val": ld(worse(d, range(0, 100))), "val": ld(d)}
    assert sc.ladder(base, {**base, "india_val": ld(worse(d, light))}, **OK)["items"]["3_tone"] is True and sc.ladder(base, {**base, "india_val": ld(worse(d, dark))}, **OK)["items"]["3_tone"] is False
