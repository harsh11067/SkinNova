"""Deterministic safety rules — Python mirror of android `safety/RedFlagRules.kt` + `TierResolver.kt`.

contracts.md §4. Both implementations run the same fixtures (tests/fixtures/redflag_cases.json,
tier_cases.json). Change order: contracts.md → fixtures → Kotlin + Python.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from ml.common.schema import TIER_RANK, max_tier

# v4 (plan_v4 §B2): answers to the fixed safety questions, stored as answers["safety"] = list of keys answered "yes" (missing/None = not asked).
SAFETY_FIRST = ["blisters", "hives", "face_swelling", "breathing_trouble", "new_medicine_8w"]          # always on the safety card


def safety_followups(a: dict) -> list[str]:
    """Extra safety questions opened by a cue (SF2). Order = display order; pure function, Kotlin twin RedFlagRules.safetyFollowups."""
    s = set(a.get("safety") or [])
    fever, infant_possible = bool(a.get("fever_or_unwell")), a.get("age_band") == "lt_12"
    q = []
    if s & {"blisters", "new_medicine_8w"}:
        q.append("sores_mucosa")
    if "blisters" in s:
        q.append("near_eye")
    if fever:
        q += ["non_fading", "hot_red_spreading"]
    if fever or "blisters" in s:
        q += ["known_eczema", "clustered_sores"]
    if fever and infant_possible:
        q.append("infant_lt_3m")
    return q


def apply_safety(r: "RuleResult", a: dict) -> "RuleResult":
    """R9–R15. Answers whose question is not (or no longer) shown are ignored, so a stale tick can never fire a rule."""
    if a.get("safety") is None:
        return r
    shown = set(SAFETY_FIRST) | set(safety_followups(a))
    s = {k for k in a["safety"] if k in shown}
    fever = a["fever_or_unwell"]
    if {"blisters", "sores_mucosa", "new_medicine_8w"} <= s:
        r.raise_to("URGENT", "R9", "rf_r9")
    if fever and "non_fading" in s:
        r.raise_to("URGENT", "R10", "rf_r10")
    if "breathing_trouble" in s or {"hives", "face_swelling"} <= s:      # trouble breathing alone is enough: never wait for hives
        r.raise_to("URGENT", "R11", "rf_r11")
    if {"blisters", "near_eye"} <= s and a["pain"] >= 1:
        r.raise_to("URGENT", "R12", "rf_r12")
    if fever and "hot_red_spreading" in s and a["pain"] >= 1:
        r.raise_to("URGENT", "R13", "rf_r13")
    if fever and {"known_eczema", "clustered_sores"} <= s:
        r.raise_to("URGENT", "R14", "rf_r14")
    if fever and "infant_lt_3m" in s:
        r.raise_to("URGENT", "R15", "rf_r15")
    return r


LESION_CHANGES = {"growing", "changing_color", "changing_shape"}
LONG_DURATIONS = {"1_4w", "1_6m", "gt_6m"}
CLASS_FLOOR_P = 0.15
SUSPICIOUS_P = 0.15


@dataclass
class RuleResult:
    tier: str = "LOW"
    fired: list[str] = field(default_factory=list)       # e.g. ["R1", "R5"]
    messages: list[str] = field(default_factory=list)    # strings.xml keys: rf_r1 …
    force_uncertainty_high: bool = False

    def raise_to(self, tier: str, rule: str, msg_key: str | None = None):
        self.tier = max_tier(self.tier, tier)
        if rule not in self.fired:
            self.fired.append(rule)
        if msg_key and msg_key not in self.messages:
            self.messages.append(msg_key)


def _top3(cv: list[dict]) -> list[dict]:
    return sorted(cv, key=lambda s: -s["p"])[:3]


def evaluate(answers: dict, cv: list[dict], labels: dict, *, quality_forced: bool = False,
             timeline: dict | None = None) -> RuleResult:
    """answers: QuestionnaireAnswers dict; cv: [{"key","p"}] calibrated probs (any length)."""
    meta = {c["key"]: c for c in labels["classes"]}
    top3 = _top3(cv)
    r = RuleResult()
    a = answers
    # R1 possible infection
    if a["fever_or_unwell"] and (a["pain"] >= 2 or a["changing"] == "spreading"):
        r.raise_to("URGENT", "R1", "rf_r1")
    # R2 changing lesion
    if a["changing"] in LESION_CHANGES and any(meta[s["key"]]["lesion_type"] for s in top3 if s["key"] in meta):
        r.raise_to("HIGH", "R2", "rf_r2")
    # R3 bleeding/crusting that persists
    if a["bleeding_or_crusting"] and a["duration"] in LONG_DURATIONS:
        r.raise_to("HIGH", "R3", "rf_r3")
    # R4 suspicious lesion probability
    sus = next((s["p"] for s in cv if s["key"] == "suspicious_lesion"), 0.0)
    if sus >= SUSPICIOUS_P:
        r.raise_to("HIGH", "R4", "rf_r4")
    # R5 child
    if a["age_band"] == "lt_12":
        r.raise_to("MODERATE", "R5", "rf_r5")
    # R6 painful face/groin
    if a["body_site"] in {"groin", "face"} and a["pain"] >= 2:
        r.raise_to("MODERATE", "R6", "rf_r6")
    # R7 household spread
    if a["others_affected"] and a["itch"] >= 2:
        r.raise_to("MODERATE", "R7", "rf_r7")
    # R8 forced past quality gate
    if quality_forced:
        r.force_uncertainty_high = True
        if "R8" not in r.fired:
            r.fired.append("R8")
            r.messages.append("rf_r8")
    apply_safety(r, a)
    if timeline:
        apply_timeline(r, timeline)
    return r


def apply_timeline(r: RuleResult, t: dict) -> RuleResult:
    """T1–T3. confidence=low disables T1/T2 (contracts §8); T3 still allowed."""
    if not t.get("align_ok"):
        return r
    conf_ok = t.get("confidence") == "ok"
    lesion = bool(t.get("lesion_type"))
    area = t.get("area_ratio")
    contrast = t.get("contrast_delta")
    if conf_ok and lesion and t.get("coin_in_both") and area is not None and area >= 1.25:
        r.raise_to("HIGH", "T1", "rf_t1")
    if conf_ok and lesion and contrast is not None and contrast >= max(5.0, 2 * t.get("noise_contrast", 0.0)):
        r.raise_to("HIGH", "T2", "rf_t2")
    if (not lesion) and area is not None and area >= 1.5:
        r.raise_to("MODERATE", "T3", "rf_t3")
    return r


def class_floor(cv: list[dict], labels: dict, leaves: list[dict] | None = None, floors: dict | None = None) -> str:
    """tier_floor of any class in top-3 with calibrated p ≥ 0.15.

    With the photo model's own classes ([leaves]) and assets/safety/leaf_floors.json ([floors]) the folded key "other" adds the floors
    of its classes that reach p ≥ 0.15 instead of its own MODERATE (ml/eval/leaf_floors.py); it keeps MODERATE when none of them does
    (a spread-out answer) or when the classes are not the ones the table knows. Every other key is unchanged, so this only lowers the
    floor that "other" alone set, and raises it for its serious classes."""
    meta = {c["key"]: c for c in labels["classes"]}
    floor = "LOW"
    for s in _top3(cv):
        if s["p"] >= CLASS_FLOOR_P and s["key"] in meta:
            f = meta[s["key"]]["tier_floor"]
            if s["key"] == "other":
                f = other_floor(leaves, floors, f)
            floor = max_tier(floor, f)
    return floor


def other_floor(leaves: list[dict] | None, floors: dict | None, default: str) -> str:
    if not leaves or not floors or any(x["key"] not in floors["floor"] for x in leaves):
        return default
    own = [floors["floor"][x["key"]] for x in leaves if floors["old"][x["key"]] == "other" and x["p"] >= floors["p"]]
    if not own:
        return default
    out = "LOW"
    for t in own:
        out = max_tier(out, t)
    serious = any(floors["floor"][x["key"]] == "HIGH" and x["p"] >= floors["guard"] for x in leaves)
    return default if serious and TIER_RANK[out] < TIER_RANK[default] else out


def llm_tier(tier: str | None, llm_keys: list[str], cv: list[dict], labels: dict, leaves: list[dict] | None, floors: dict | None) -> str | None:
    """The language model's tier, except a MODERATE that only repeats the folded "other" key's old floor.

    Its training target was max(rules, class_floor(cv), floor of the true class) on the folded view, so it learned "other leads ->
    MODERATE". When the class-by-class floor is lower, and none of the model's own categories has a floor of MODERATE or more, that
    MODERATE is no new evidence and is dropped. HIGH and URGENT from the model always stand; it still can never lower anything."""
    if tier != "MODERATE" or not leaves or not floors:
        return tier
    meta = {c["key"]: c for c in labels["classes"]}
    if class_floor(cv, labels) != "MODERATE" or TIER_RANK[class_floor(cv, labels, leaves, floors)] >= TIER_RANK["MODERATE"]:
        return tier
    if any(k != "other" and k in meta and TIER_RANK[meta[k]["tier_floor"]] >= TIER_RANK["MODERATE"] for k in llm_keys):
        return tier
    return None


def resolve_tier(llm_tier: str | None, rule_tier: str, floor: str, timeline_tier: str | None = None) -> str:
    """TierResolver: monotone max. The LLM can raise but never lower."""
    tiers = [rule_tier, floor] + [t for t in (llm_tier, timeline_tier) if t in TIER_RANK]
    return max_tier(*tiers)


MOLE_MAJOR = {"size", "shape", "colour"}
MOLE_MINOR = {"d7", "inflamed", "oozing", "sensation"}


def mole_score(ticks) -> int:
    return 2 * sum(t in MOLE_MAJOR for t in ticks) + sum(t in MOLE_MINOR for t in ticks)


def mole_check(ticks, acral: bool, not_healing: bool) -> tuple[str, str | None]:
    """Twin of RedFlagRules.moleCheck: NICE NG12 weighted 7-point checklist (>= 3 points -> HIGH), acral / nail sign -> HIGH,
    a sore not healed for 4 weeks -> HIGH, 1-2 points -> MODERATE."""
    ticks = set(ticks)
    if not ticks <= MOLE_MAJOR | MOLE_MINOR:
        raise ValueError(f"unknown sign in {sorted(ticks)}")
    score = mole_score(ticks)
    if score >= 3:
        return "HIGH", "rf_m1"
    if acral:
        return "HIGH", "rf_m2"
    if not_healing:
        return "HIGH", "rf_m3"
    if score >= 1:
        return "MODERATE", "rf_m4"
    return "LOW", None


def glass_check(not_fading: bool, unwell: bool) -> tuple[str, str | None]:
    if not_fading and unwell:
        return "URGENT", "rf_r10"
    if not_fading:
        return "HIGH", "rf_g1"
    return "LOW", None


def reaction_check(mucosa: bool, peeling: bool) -> tuple[str, str | None]:
    return ("URGENT", "rf_r9") if (mucosa or peeling) else ("LOW", None)


def signs_wanted(leaves: dict, p: float, guard: float) -> list[str]:
    """Twin of RedFlagRules.signsWanted: leaves = {leaf key: probability}."""
    at = lambda k: float(leaves.get(k, 0.0))
    out = []
    if at("drug_eruption") >= guard or at("bullous") >= guard: out.append("reaction")
    if at("vasculitis_purpura") >= guard: out.append("glass")
    if at("suspicious_lesion") >= guard or at("benign_lesion") >= p or at("other_growths") >= p: out.append("mole")
    if at("granulomatous") >= p: out.append("leprosy")
    return out


def leprosy_check(patch: bool, feeling: str, nerve: bool) -> tuple[str, str | None]:
    """plan_v4 §B3 (WHO sign): a pale/reddish patch with definite loss of feeling → HIGH. Refer-only; no image is used.
    feeling ∈ same | reduced | unsure. Nerve signs or an unclear test with a patch → MODERATE (a health worker should repeat it)."""
    if patch and feeling == "reduced":
        return "HIGH", "rf_l1"
    if nerve or (patch and feeling == "unsure"):
        return "MODERATE", "rf_l2"
    return "LOW", None


# ---------------- v5 features (plan_v4 B4, B7). Twins: android features/Features.kt; fixtures tests/fixtures/features_cases.json ----------------
def checkin_rule(days: int, answer: str) -> tuple[str, str | None]:
    """T4: same or worse after 14 days of self-care → MODERATE. Getting worse counts on any day (stricter than the plan). Better never lowers anything."""
    if answer not in ("better", "same", "worse"):
        raise ValueError(answer)
    return ("MODERATE", "rf_t4") if answer == "worse" or (answer == "same" and days >= 14) else ("LOW", None)


# Topical corticosteroids (INN names; ester suffixes and the Indian label spellings below). Ingredient names only: never a brand.
STEROIDS = {"clobetasol": "very strong", "halobetasol": "very strong", "ulobetasol": "very strong", "betamethasone": "strong", "beclomethasone": "strong", "beclometasone": "strong", "mometasone": "strong", "fluticasone": "strong", "triamcinolone": "strong",
            "fluocinolone": "strong", "fluocinonide": "strong", "halcinonide": "strong", "halometasone": "strong", "diflucortolone": "strong", "desoximetasone": "strong", "desoxymetasone": "strong", "methylprednisolone": "strong", "prednicarbate": "strong",
            "hydrocortisone": "mild", "desonide": "mild", "clobetasone": "moderate", "alclometasone": "mild", "fluocortolone": "moderate", "dexamethasone": "moderate", "prednisolone": "mild", "budesonide": "strong"}


def _norm(t: str) -> list[str]:
    import re
    return re.findall(r"[a-z]+", t.lower())


def _near(a: str, b: str) -> bool:
    """One wrong, missing or extra letter (label print, typing); only for words of ≥ 8 letters, so short words cannot collide."""
    if a == b: return True
    if min(len(a), len(b)) < 8 or abs(len(a) - len(b)) > 1: return False
    if len(a) == len(b): return sum(x != y for x, y in zip(a, b)) == 1
    s, l = (a, b) if len(a) < len(b) else (b, a); i = 0
    while i < len(s) and s[i] == l[i]: i += 1
    return s[i:] == l[i + 1:]


def cream_check(text: str, fungal_possible: bool, site: str, age_band: str) -> dict:
    """What the person says is printed on the tube → which steroid names were found. Never says a product is safe, never names a brand, never suggests another medicine (SF7)."""
    words = _norm(text); found = sorted({s for w in words for s in ([w] if w in STEROIDS else [k for k in STEROIDS if _near(w, k)])})      # an exact name wins over look-alike names
    if len("".join(words)) < 4: return {"status": "unreadable", "found": [], "tier": "LOW", "reasons": []}
    if not found: return {"status": "none_found", "found": [], "tier": "LOW", "reasons": []}
    reasons = [r for r, on in (("fungal", fungal_possible), ("sensitive_site", site in ("face", "groin")), ("child", age_band == "lt_12")) if on]
    return {"status": "steroid", "found": found, "tier": "MODERATE" if reasons else "LOW", "reasons": reasons}
