"""Reference action for a study case: Harsh's action table v1 + raise-only modifiers. A modifier whose facts are not on the record is UNKNOWN, never assumed absent:
the case then needs the co-investigator's decision (rule ND-e3)."""
from __future__ import annotations

import json
import re
from pathlib import Path

LEVELS = ("home", "routine", "soon", "urgent"); RANK = {k: i for i, k in enumerate(LEVELS)}
INFECTION = {"tinea", "other_fungal", "candidiasis", "other_bacterial", "folliculitis_boils", "other_viral", "warts", "scabies"}      # fungal, bacterial, viral, parasitic infection leaves
FILE = Path(__file__).parent / "action_table.json"


def load(path=FILE) -> tuple[dict, dict]:
    t = json.loads(Path(path).read_text()); a: dict = {}
    for k, v in t["base"].items():
        if k not in RANK: raise ValueError(f"unknown level {k}")
        for c in v:
            if c in a: raise ValueError(f"{c} is in two levels")
            a[c] = k
    return a, t


def approved(t: dict) -> bool:
    return bool(t.get("approved_by")) and bool(t.get("approved_on")) and t.get("sources_complete") is True and "not approved" not in t["status"].lower()


def _any(*v):
    """Three-valued OR: True wins; otherwise unknown (None) stays unknown."""
    return True if any(x is True for x in v) else None if any(x is None for x in v) else False


def _and(*v):
    return False if any(x is False for x in v) else None if any(x is None for x in v) else True


def modifiers(leaf: str, f: dict) -> dict[str, tuple[bool | None, str]]:
    """f: facts with True / False / None (unknown): blisters, mucosal_sores, fever_or_unwell, vesicles, upper_face, age_lt_3m, age_lt_12, face_swelling, infant, infected, widespread, new_or_changing, red_flag_tier (LOW…URGENT or None)."""
    g = lambda k: f.get(k)
    lesion = {"URGENT": "urgent", "HIGH": "soon", "MODERATE": "routine", "LOW": "home"}
    rf = g("red_flag_tier")
    return {"M1": (_and(leaf in ("drug_eruption", "bullous"), _any(g("blisters"), g("mucosal_sores"))), "urgent"), "M2": (_and(leaf in ("vasculitis_purpura", "other_bacterial", "folliculitis_boils"), g("fever_or_unwell")), "urgent"),
            "M3": (_and(leaf == "other_viral", g("vesicles"), g("upper_face")), "urgent"), "M4": (_and(g("age_lt_3m"), g("fever_or_unwell")), "urgent"), "M5": (_and(leaf in INFECTION, g("age_lt_12")), "soon"),
            "M6": (_any(_and(leaf == "contact_dermatitis", g("face_swelling")), _and(leaf in ("eczema_atopic", "other_eczema"), _any(g("infant"), g("infected"), g("widespread")))), "soon"),
            "M7": (_and(leaf == "benign_lesion", g("new_or_changing")), "soon"), "M8": (None if rf is None else RANK[lesion[rf]] > 0, lesion.get(rf, "home"))}


def reference(leaf: str, facts: dict, base: dict) -> dict:
    lv, fired, unknown = base[leaf], [], []
    for k, (on, to) in modifiers(leaf, facts).items():
        if on is None and (k == "M8" or RANK[to] > RANK[base[leaf]]):
            unknown.append(k)
        elif on and RANK[to] > RANK[lv]:
            lv = to; fired.append(k)
    return {"base": base[leaf], "action": lv, "fired": fired, "unknown": [k for k in unknown if k == "M8" or RANK[modifiers(leaf, facts)[k][1]] > RANK[lv]]}


def dermacon_facts(age: str, body: str, desc: str) -> dict:
    """What the DermaCon-IN record can settle. A descriptor that is listed is present; a missing one is NOT proof of absence, so it stays unknown."""
    d, b = str(desc).lower(), str(body).lower(); has = lambda *w: True if any(x in d for x in w) else None
    m = re.match(r"\s*(\d+)\s*-\s*(\d+)", str(age)); lo, hi = (int(m[1]), int(m[2])) if m else (None, None)
    child = None if m is None else True if hi <= 11 else False if lo >= 12 else None
    baby = None if m is None else False if lo >= 1 else None
    face = any(x in b for x in ("face", "forehead", "eyelid", "nose", "periorbital", "head"))
    return {"blisters": has("vesicle", "bulla"), "vesicles": has("vesicle"), "mucosal_sores": True if "mucos" in b and has("erosion", "ulcer") else None, "upper_face": None if face or not b or b == "nan" else False, "age_lt_12": child, "age_lt_3m": baby, "infant": baby,
            "fever_or_unwell": None, "face_swelling": None if face else False, "infected": None, "widespread": None, "new_or_changing": None, "red_flag_tier": None}
