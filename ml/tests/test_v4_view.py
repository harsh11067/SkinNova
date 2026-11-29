import json

import numpy as np
import pytest

from ml.common.paths import REPORTS
from ml.common.schema import TIER_RANK
from ml.common.v4_view import check_map, old_scores
from ml.eval.redflags import class_floor, evaluate
from ml.tests.test_safety import KEYS, LABELS

F = REPORTS / "v4" / "classes_v4b0.json"
C = json.loads(F.read_text()) if F.exists() else None
need = pytest.mark.skipif(C is None, reason="split not built")


@need
def test_real_map_is_complete_and_suspicious_is_exact(): check_map(C["old"], C["classes"], KEYS)


@need
def test_bad_maps_are_refused():
    for ch in ({"tinea": "tinnea"}, {"suspicious_lesion": "benign_lesion"}, {"benign_lesion": "suspicious_lesion"}):
        with pytest.raises(ValueError): check_map({**C["old"], **ch}, C["classes"], KEYS)
    with pytest.raises(ValueError): check_map({k: v for k, v in C["old"].items() if k != "tinea"}, C["classes"], KEYS)


@need
def test_mass_is_conserved_and_suspicious_never_diluted():
    r = np.random.default_rng(0)
    for _ in range(2000):
        p = dict(zip(C["classes"], r.dirichlet(np.full(len(C["classes"]), .15)))); s = {x["key"]: x["p"] for x in old_scores(p, C["old"], KEYS)}
        assert abs(sum(s.values()) - 1) < 1e-9 and s["suspicious_lesion"] == p["suspicious_lesion"] and set(s) == set(KEYS)


@need
def test_rules_still_fire_through_the_map():
    """R4 exactly at its threshold, and the class floor, for a leaf vector that spreads the rest over all other leaves."""
    a = {"body_site": "arm", "duration": "lt_1w", "itch": 0, "pain": 0, "changing": "no", "bleeding_or_crusting": False, "fever_or_unwell": False, "others_affected": False, "new_product_or_exposure": False, "age_band": "18_39", "skin_tone": "fitz_3_4"}
    o = [c for c in C["classes"] if c != "suspicious_lesion"]
    for p, want in ((.149, False), (.15, True), (.4, True), (.99, True)):
        s = old_scores({"suspicious_lesion": p, **{c: (1 - p) / len(o) for c in o}}, C["old"], KEYS); r = evaluate(a, s, LABELS); assert ("R4" in r.fired) == want, p
        if want: assert TIER_RANK[r.tier] >= TIER_RANK["HIGH"]


@need
def test_answer_rules_do_not_depend_on_the_model_at_all():
    from ml.common.paths import REPO
    for c in json.loads((REPO / "tests/fixtures/redflag_v2_cases.json").read_text()):
        n = len(C["classes"]); s = old_scores({k: 1 / n for k in C["classes"]}, C["old"], KEYS); r = evaluate(c["answers"], s, LABELS, quality_forced=c["quality_forced"], timeline=c["timeline"])
        for k in (x for x in c["expected"]["fired"] if x in {f"R{i}" for i in range(9, 16)}): assert k in r.fired, (c["id"], k)


def test_bad_vectors_are_refused():
    for v in ({}, {"tinea": .5}, {"tinea": float("nan")}, {"tinea": 1.5, "acne": -.5}):
        with pytest.raises(ValueError): old_scores(v, {"tinea": "tinea", "acne": "acne"}, ["tinea", "acne"])
    with pytest.raises(KeyError): old_scores({"new_leaf": 1.0}, {"tinea": "tinea"}, ["tinea"])
