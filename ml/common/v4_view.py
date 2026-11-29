"""One model, two views (rule ND-h17). The v4 model answers in 35 leaves; the emergency rules, the class floor and the LLM prompt keep reading the OLD keys.
old_scores(): leaf probabilities summed into the old keys, every old key present, order = the old labels.json order. Kotlin twin: ml/V4View.kt (same fixtures)."""
from __future__ import annotations

import math


def check_map(old: dict, classes: list[str], old_keys: list[str]) -> None:
    miss, bad = [c for c in classes if c not in old], sorted({v for v in old.values() if v not in old_keys})
    if miss or bad:
        raise ValueError(f"map incomplete: classes without an old key {miss}, unknown old keys {bad}")
    if old.get("suspicious_lesion") != "suspicious_lesion":
        raise ValueError("suspicious_lesion must map to itself (rule R4)")
    if [c for c in classes if old[c] == "suspicious_lesion"] != ["suspicious_lesion"]:
        raise ValueError("only the suspicious leaf may feed suspicious_lesion")


def old_scores(leaf: dict[str, float], old: dict, old_keys: list[str]) -> list[dict]:
    if not leaf or any(not math.isfinite(p) or p < 0 for p in leaf.values()) or abs(sum(leaf.values()) - 1) > 1e-2:
        raise ValueError("leaf probabilities must be finite, non-negative and sum to 1")
    s = dict.fromkeys(old_keys, 0.0)
    for k, p in leaf.items():
        s[old[k]] += p                      # KeyError on an unmapped leaf: never silently dropped
    return [{"key": k, "p": v} for k, v in s.items()]
