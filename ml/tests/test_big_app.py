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
    """The choice is explained without percentages (owner, 2026-12-08 and 2026-12-20): seconds per photo and extra memory are shown from the
    asset specs, which big_app --finish fills from the phone run (median, peak minus before); never typed by hand."""
    t = (REPO / "android/app/src/main/res/values/strings.xml").read_text(); g = lambda k: t[t.index(f'name="{k}"'):].split("</string>")[0]
    for k in ("pm_body", "pm_compact_sub", "pm_pair_sub", "pm_full_sub"): assert "%" not in g(k), k
    assert "suspicious" in g("pm_full_sub") and "%1$d seconds" in g("pm_speed") and "%2$s more memory" in g("pm_speed")
    for spec, run in (("big.json", "v7"), ("pair.json", "v8")):
        j = json.loads((REPO / "android/app/src/main/assets/cv" / spec).read_text()); f = REPO / "reports/device" / run / "big_time.json"
        if "secs" not in j: assert spec == "pair.json" and not f.exists(), f"{spec}: phone run exists but not in the spec"; continue
        ph = json.loads(f.read_text()); assert j["device_run"] == f"reports/device/{run}" and ph["n"] >= 20
        assert j["secs"] == round(ph["median_s"]) and j["extra_mb"] == ph["peak_mb"] - ph["before_mb"] and j["need_mb"] == -(-j["extra_mb"] * 12 // 1000) * 100
    assert "HAI-DEF is provided under and subject to the Health AI Developer Foundations Terms of Use found at https://developers.google.com/health-ai-developer-foundations/terms" in g("big_notice")


def test_temper_is_identity_at_one(): p = np.array([[.5, .3, .2]]); assert np.allclose(temper(p, 1.0), p)
