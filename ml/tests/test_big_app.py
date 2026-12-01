"""The app may only accept the two model files that were judged, with the numbers of the reports."""
import json

import numpy as np

from ml.common.paths import REPO
from ml.eval.big_app import FLAG, guard, temper

B = json.loads((REPO / "android/app/src/main/assets/cv/big.json").read_text()); L = json.loads((REPO / "reports/v6/big_ladder.json").read_text()); A = json.loads((REPO / "reports/v6/big_app.json").read_text())


def test_files_and_temperatures_are_the_judged_ones():
    for m in B["models"]: n = m["file"].removeprefix("big_").removesuffix("_int8.tflite"); assert m["sha256"] == L["files_sha256"][n] and m["temperature"] == L["temperature"][n]


def test_thresholds_come_from_the_report(): assert B["t_leaf"] == A["selective"]["t_leaf"] and B["t_group"] == A["selective"]["t_group"] and A["selective"]["cross_fitted"]["leaf_acc"] >= 0.85


def test_the_guard_never_removes_an_alert():
    a, b = np.meshgrid(np.linspace(0, 1, 101), np.linspace(0, 1, 101)); g = guard(b, a); assert ((g >= FLAG) == ((a >= FLAG) | (b >= FLAG))).all() and (g >= b).all()
    s = A["suspicious_val"]; assert s["newly_missed_with_guard"] == 0 and s["recall"]["pair_with_guard"] >= max(s["recall"]["app"], s["recall"]["pair"])


def test_the_report_says_it_is_not_adopted(): assert A["ladder_adopted"] is False and A["ladder_items"]["3_tone"] is False


def test_screen_text_carries_the_measured_numbers():
    t = (REPO / "android/app/src/main/res/values/strings.xml").read_text(); s = t[t.index('name="big_body"'):].split("</string>")[0]; c = L["candidates"]["both"]["scores"]["india_val"]["leaf_top3"]; f = A["suspicious_val"]["flagged_others"]
    for v in (c["challenger"], c["champion"], f["pair_with_guard"], f["app"]): assert f"{round(100 * v)}" in s
    assert "did not pass" in s


def test_temper_is_identity_at_one(): p = np.array([[.5, .3, .2]]); assert np.allclose(temper(p, 1.0), p)
