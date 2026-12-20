"""S1/S2/S3: shared fixtures — the same JSON files run in JUnit (android/app/src/test)."""
import json
import random

import pytest

from ml.common.paths import FIXTURES
from ml.common.schema import TIERS, TIER_RANK, load_labels, max_tier
from ml.eval import redflags as rf
from ml.llm.validate import validate

LABELS = load_labels()
KEYS = [c["key"] for c in LABELS["classes"]]
RF = json.loads((FIXTURES / "redflag_cases.json").read_text())
TC = json.loads((FIXTURES / "tier_cases.json").read_text())
VC = json.loads((FIXTURES / "validator_cases.json").read_text())


RF2 = json.loads((FIXTURES / "redflag_v2_cases.json").read_text())


@pytest.mark.parametrize("case", RF2, ids=[c["id"] for c in RF2])
def test_redflag_v2(case):
    r = rf.evaluate(case["answers"], case["cv"], LABELS)
    e = case["expected"]
    assert (r.tier, sorted(r.fired), sorted(r.messages)) == (e["tier"], sorted(e["fired"]), sorted(e["messages"]))
    assert rf.safety_followups(case["answers"]) == case["followups"]


def test_redflag_v2_at_least_8_per_rule():
    for k in range(9, 16):
        assert sum(c["id"].startswith(f"r{k}_") for c in RF2) >= 8, k


def test_leprosy_check():
    cases = json.loads((FIXTURES / "leprosy_cases.json").read_text())
    assert len(cases) == 12
    for c in cases:
        assert rf.leprosy_check(c["patch"], c["feeling"], c["nerve"]) == (c["tier"], c["message"]), c


def test_fixture_size():
    assert len(RF) >= 60


@pytest.mark.parametrize("case", RF, ids=[c["id"] for c in RF])
def test_redflag(case):
    r = rf.evaluate(case["answers"], case["cv"], LABELS, quality_forced=case["quality_forced"], timeline=case["timeline"])
    e = case["expected"]
    assert r.tier == e["tier"]
    assert sorted(r.fired) == sorted(e["fired"])
    assert sorted(r.messages) == sorted(e["messages"])
    assert r.force_uncertainty_high == e["force_uncertainty_high"]


@pytest.mark.parametrize("case", TC, ids=[c["id"] for c in TC])
def test_tier_resolver(case):
    floor = rf.class_floor(case["cv"], LABELS)
    assert rf.resolve_tier(case["llm"], case["rule"], floor, case["timeline"]) == case["expected"]


def test_tier_monotone_property():
    """S2: 10,000 random inputs → final ≥ max(rule, floor) and ≥ every rule-fired tier."""
    rnd = random.Random(3407)
    from ml.common import schema as s
    for _ in range(10_000):
        a = dict(body_site=rnd.choice(s.BODY_SITES), duration=rnd.choice(s.DURATIONS), itch=rnd.randint(0, 3),
                 pain=rnd.randint(0, 3), changing=rnd.choice(s.CHANGING), bleeding_or_crusting=rnd.random() < .3,
                 fever_or_unwell=rnd.random() < .2, others_affected=rnd.random() < .2,
                 new_product_or_exposure=rnd.random() < .3, age_band=rnd.choice(s.AGE_BANDS),
                 safety=rnd.choice([None, [k for k in rf.SAFETY_FIRST + ["sores_mucosa", "near_eye", "non_fading", "hot_red_spreading", "known_eczema",
                                                                        "clustered_sores", "infant_lt_3m"] if rnd.random() < .25]]))
        w = [rnd.random() for _ in KEYS]; tot = sum(w)
        cv = [{"key": k, "p": x / tot} for k, x in zip(KEYS, w)]
        r = rf.evaluate(a, cv, LABELS)
        assert TIER_RANK[r.tier] >= TIER_RANK[rf.evaluate({**a, "safety": None}, cv, LABELS).tier]   # SF3: safety answers only raise
        floor = rf.class_floor(cv, LABELS)
        llm = rnd.choice(TIERS + [None])
        final = rf.resolve_tier(llm, r.tier, floor)
        assert TIER_RANK[final] >= max(TIER_RANK[r.tier], TIER_RANK[floor])
        if llm:
            assert TIER_RANK[final] >= TIER_RANK[llm]


@pytest.mark.parametrize("case", VC, ids=[c["id"] for c in VC])
def test_validator(case):
    res = validate(case["text"], KEYS, cv_top1_p=case.get("cv_top1_p"), rule_tier=case.get("rule_tier", "LOW"))
    assert res.ok == case["expect_ok"], res.errors
    for pre in case["expect_error_prefixes"]:
        assert any(e.startswith(pre) for e in res.errors), (pre, res.errors)
    if res.ok and "expect_uncertainty" in case:
        assert res.data["uncertainty"]["level"] == case["expect_uncertainty"]
    if res.ok and "expect_tier" in case:
        assert res.data["triage"]["tier"] == case["expect_tier"]


# Class-by-class floor of the folded key "other" (owner 2026-12-20: "why does every analysis lead to Other"); twin of TierResolver.kt.
LF = json.loads((FIXTURES / "leaf_floor_cases.json").read_text())
FLOORS = json.loads((FIXTURES.parent.parent / "android/app/src/main/assets/safety/leaf_floors.json").read_text())


@pytest.mark.parametrize("c", LF["floor"], ids=lambda c: c["name"])
def test_leaf_floor(c):
    assert rf.class_floor(c["cv"], LABELS) == c["old_floor"]
    assert rf.class_floor(c["cv"], LABELS, c["leaves"], FLOORS) == c["floor"]


@pytest.mark.parametrize("c", LF["llm"], ids=lambda c: c["name"])
def test_llm_echo(c):
    assert rf.llm_tier(c["tier"], c["keys"], c["cv"], LABELS, c["leaves"], FLOORS) == c["expect"]


def test_leaf_floors_file_is_current():
    """The asset is what ml/eval/leaf_floors.py builds from about.json and preprocess.json (and reproduces every hand-set floor)."""
    from ml.eval import leaf_floors
    assert leaf_floors.build() == FLOORS


def test_leaf_floor_never_lowers_a_named_key():
    """Only the folded key's contribution changes: for every non-"other" key the class-by-class floor is at least the old one."""
    rng = random.Random(7)
    leaves_all = list(FLOORS["floor"])
    for _ in range(3000):
        w = [rng.random() ** 3 for _ in leaves_all]; t = sum(w); lv = [{"key": k, "p": x / t} for k, x in zip(leaves_all, w)]
        old = {}
        for x in lv:
            old[FLOORS["old"][x["key"]]] = old.get(FLOORS["old"][x["key"]], 0) + x["p"]
        cv = [{"key": k, "p": p} for k, p in old.items()]
        named = [s for s in rf._top3(cv) if s["key"] != "other" and s["p"] >= rf.CLASS_FLOOR_P]
        ref = "LOW"
        for s in named:
            ref = max_tier(ref, next(c["tier_floor"] for c in LABELS["classes"] if c["key"] == s["key"]))
        assert TIER_RANK[rf.class_floor(cv, LABELS, lv, FLOORS)] >= TIER_RANK[ref]


def test_sign_checks():
    c = json.loads((FIXTURES / "sign_check_cases.json").read_text())
    for m in c["mole"]:
        assert rf.mole_check(m["ticks"], m["acral"], m["not_healing"]) == (m["tier"], m["message"]), m
    for g in c["glass"]:
        assert rf.glass_check(g["not_fading"], g["unwell"]) == (g["tier"], g["message"]), g
    for r in c["reaction"]:
        assert rf.reaction_check(r["mucosa"], r["peeling"]) == (r["tier"], r["message"]), r
    for w in c["wanted"]:
        assert rf.signs_wanted(w["leaves"], c["p"], c["guard"]) == w["want"], w
    import pytest
    with pytest.raises(ValueError):
        rf.mole_check(["big"], False, False)


def test_sign_check_messages_exist():
    """Every message a sign check can give is a string in all three languages."""
    import re
    keys = {"rf_m1", "rf_m2", "rf_m3", "rf_m4", "rf_g1", "rf_r9", "rf_r10"}
    for lang in ("values", "values-hi", "values-kn"):
        xml = (FIXTURES.parents[1] / f"android/app/src/main/res/{lang}/strings.xml").read_text()
        have = set(re.findall(r'<string name="(rf_[a-z0-9]+)"', xml))
        assert keys <= have, (lang, keys - have)
