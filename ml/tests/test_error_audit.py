import json

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from ml.common.paths import REPO, REPORTS
from ml.eval import error_audit as ea
from ml.eval.error_audit import LOOKALIKE, audit, bad_quality, cause

G = {"tinea": "fungal", "candidiasis": "fungal", "eczema_atopic": "eczema", "vitiligo": "pig", "acne": "app", "other_eczema": "eczema", "contact_dermatitis": "eczema"}


@pytest.mark.parametrize("a,want", [(("tinea", "eczema_atopic", 4, True), "U"), (("other_eczema", "tinea", 5, True), "T"), (("tinea", "eczema_atopic", 5, True), "Q"), (("tinea", "eczema_atopic", 5, False), "A-list"),
                                    (("eczema_atopic", "tinea", 5, False), "A-list"), (("eczema_atopic", "contact_dermatitis", 5, False), "A-group"), (("vitiligo", "acne", 5, False), "X")])
def test_first_cause_order(a, want): assert cause(*a, G) == want


def test_lookalike_list_is_the_committed_one():
    """The list in code must equal the rule written before the audit, pair for pair."""
    row = next(l for l in (REPO / "docs/rules.md").read_text().splitlines() if l.startswith("| LOOKALIKE")); pairs = set()
    for part in row.split("fixed now:")[1].rstrip("| ").split(" · "):
        a, b = part.strip().split(" with "); pairs |= {frozenset((a.strip(), x.strip())) for x in b.split(",")}
    assert pairs == LOOKALIKE


def test_every_lookalike_class_exists():
    f = REPORTS / "v4" / "classes_v4b0.json"
    if not f.exists(): pytest.skip("split not built")
    cl = set(json.loads(f.read_text())["classes"]); assert all(p <= cl for p in LOOKALIKE), [p - cl for p in LOOKALIKE if not p <= cl]


def frame(y, said, cert=None):
    cl = sorted(G); P = np.full((len(y), len(cl)), .01); P[range(len(y)), [cl.index(k) for k in said]] = .9
    return pd.DataFrame(P, columns=[f"p_{k}" for k in cl]).assign(y=y, case_id=range(len(y)), tone=["fitz_3", "fitz_5_6"] * (len(y) // 2), certainty=cert or 5)


def test_a_feature_as_common_in_correct_answers_explains_nothing():
    d = frame(["tinea"] * 40, ["tinea"] * 20 + ["acne"] * 20); r = audit(d, G, np.ones(40, bool)); assert r["first_cause"]["Q"] == 20 and r["feature_vs_correct"]["Q"]["excess"] == 0 and r["biggest"] != "Q"


def test_counts_add_up_and_tone_difference():
    d = frame(["tinea"] * 40, ["tinea", "eczema_atopic"] * 20); r = audit(d, G, np.zeros(40, bool)); assert sum(r["first_cause"].values()) == r["errors"] == 20 and r["biggest"] == "A"
    s = r["S_error_rate_FST_V-VI_minus_III"]; assert s["diff"] == 1.0 and s["ci95"] == [1.0, 1.0]


def test_quality_uses_the_apps_limits(tmp_path):
    kt = (REPO / "android/app/src/main/java/com/skinnova/app/ml/QualityGate.kt").read_text(); assert all(f"{n} = {v}" in kt for n, v in (("BLUR_MIN", ea.BLUR_MIN), ("LUMA_MIN", ea.LUMA_MIN), ("LUMA_MAX", ea.LUMA_MAX), ("MIN_SIDE", ea.MIN_SIDE)))
    n = np.random.default_rng(0).integers(0, 255, (300, 300, 3), np.uint8); Image.fromarray(n).save(tmp_path / "a.png"); Image.new("RGB", (300, 300), (120, 90, 80)).save(tmp_path / "b.png"); assert not bad_quality(tmp_path / "a.png") and bad_quality(tmp_path / "b.png")
