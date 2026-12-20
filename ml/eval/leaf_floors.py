"""Advice floor per photo-model class (owner 2026-12-20: "why does every analysis lead to Other").

The photo models answer in 35 classes; the app folds 26 of them into one key, "other", whose floor is MODERATE. Summed, that key led almost
every result, so hives, warts or normal skin read "See a doctor soon". The floor is now read class by class for the folded part.

Rule (one formula for every class, from assets/care/about.json, the app's own "how soon" per condition):
  watch -> LOW;  weeks or days -> MODERATE;  serious and days -> HIGH.
It reproduces the hand-set floor of all 9 classes that have their own key (checked below; the build fails otherwise).
other_skin ("a skin change the model cannot place") keeps the old "other" floor, MODERATE.
Guard: the folded part never lowers the floor while any HIGH class (suspicious spot, blistering, purpura, drug rash) has p >= 0.03
(chosen on validation photos only: reports/v8/leaf_floor_effect.json).

  python -m ml.eval.leaf_floors          # writes android/app/src/main/assets/safety/leaf_floors.json
"""
from __future__ import annotations

import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
ASSETS = REPO / "android/app/src/main/assets"
OUT = ASSETS / "safety/leaf_floors.json"
KEEP_OTHER = {"other_skin"}
GUARD = 0.03


def floor_of(entry: dict) -> str:
    if entry["level"] == "serious" and entry["soon"] == "days":
        return "HIGH"
    return "LOW" if entry["soon"] == "watch" else "MODERATE"


def build() -> dict:
    about = json.loads((ASSETS / "care/about.json").read_text())["conditions"]
    pre = json.loads((ASSETS / "cv/preprocess.json").read_text())
    labels = {c["key"]: c["tier_floor"] for c in json.loads((ASSETS / "labels.json").read_text())["classes"]}
    old = pre["old"]
    floor = {k: (labels["other"] if k in KEEP_OTHER else floor_of(about[k])) for k in pre["classes"]}
    own = {k: v for k, v in old.items() if v != "other"}
    bad = {k: (floor[k], labels[v]) for k, v in own.items() if floor[k] != labels[v]}
    if bad:
        raise SystemExit(f"formula disagrees with the hand-set floors: {bad}")
    return {"rule": __doc__.split("Rule")[1].split("\n\n")[0].strip(), "p": 0.15, "guard": GUARD, "old": old, "floor": floor}


def main() -> None:
    d = build()
    OUT.write_text(json.dumps(d, indent=1, ensure_ascii=False) + "\n")
    folded = {k: v for k, v in d["floor"].items() if d["old"][k] == "other"}
    print(OUT.relative_to(REPO), {t: sorted(k for k, v in folded.items() if v == t) for t in ("LOW", "MODERATE", "HIGH")})


if __name__ == "__main__":
    main()
