"""The app may only accept the pack's model files that were judged (V7-FINAL: DINOv2-35, DINOv2-48, MedSigLIP), with the numbers of the reports."""
import json

import numpy as np

from ml.common.paths import REPO
from ml.eval.big_app import FLAG, guard, temper

B = json.loads((REPO / "android/app/src/main/assets/cv/big.json").read_text()); L = json.loads((REPO / "reports/v7/v7pack_ladder.json").read_text()); A = json.loads((REPO / "reports/v7/v7pack_app.json").read_text())


def test_files_and_temperatures_are_the_judged_ones():
    for m in B["models"]: n = m["file"].removeprefix("big_").removesuffix("_int8.tflite"); assert m["sha256"] == L["files_sha256"][n] and m["temperature"] == L["temperature"][n]


def test_thresholds_come_from_the_report():
    """V5-sel: t_leaf is the smallest threshold with leaf accuracy >= 85 % among committed india_val photos (in sample);
    the 5-fold cross-fitted accuracy is the honest headline the screen reports, not a bar."""
    S = A["selective"]; assert B["t_leaf"] == S["t_leaf"] and B["t_group"] == S["t_group"] and S["in_sample_optimistic"]["leaf_acc"] >= 0.85
    assert 0 < S["cross_fitted"]["leaf_acc"] <= 1 and S["cross_fitted"]["leaf_share"] > 0


def test_the_guard_never_removes_an_alert():
    a, b = np.meshgrid(np.linspace(0, 1, 101), np.linspace(0, 1, 101)); g = guard(b, a); assert ((g >= FLAG) == ((a >= FLAG) | (b >= FLAG))).all() and (g >= b).all()
    s = A["suspicious_val"]; assert s["newly_missed_with_guard"] == 0 and s["recall"]["pair_with_guard"] >= max(s["recall"]["app"], s["recall"]["pair"])


def test_the_report_says_it_is_not_adopted():
    """Not the default: the device item is decided on the phone and MedSigLIP never ships (V7-FINAL); the report must say so."""
    assert A["ladder_adopted"] is False and L["replace_champion"] is False and A["members"] == L["members"] == ["dinov2b", "dinov2b48", "medsiglip"]


def test_screen_text_carries_the_measured_numbers():
    """Test numbers from the final exam (india_test, run once); harmless-spot alerts from validation (india_test has 4 cancers only)."""
    t = (REPO / "android/app/src/main/res/values/strings.xml").read_text(); s = t[t.index('name="big_body"'):].split("</string>")[0]
    E = json.loads((REPO / "reports/v7/final_exam.json").read_text()); dark = E["top3_by_tone"]["fitz_5_6"]; f = A["suspicious_val"]["flagged_others"]
    for v in (E["pack"]["leaf_top3"]["value"], E["v4b0"]["leaf_top3"]["value"], dark["pack_top3"], dark["v4b0_top3"], f["pair_with_guard"], f["app"]): assert f"{round(100 * v)}" in s
    assert "test photos" in s


def test_temper_is_identity_at_one(): p = np.array([[.5, .3, .2]]); assert np.allclose(temper(p, 1.0), p)
