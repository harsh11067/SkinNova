"""V7 library: assets/library/leaf_cards.json (library-only notes for conditions the photo models name without a condition card)."""
import json
import re

from ml.common.paths import REPO

A = REPO / "android/app/src/main/assets"
CARDS = json.loads((A / "library/leaf_cards.json").read_text())["leaves"]
RX = [l.strip().lower() for l in (A / "safety/rx_terms.txt").read_text().splitlines() if l.strip() and not l.startswith("#")]
DOSE = re.compile(r"\b\d+(\.\d+)?\s?(mg|mcg|g|ml|%|IU)(?![A-Za-z])", re.I)


def texts(c):
    yield c["summary"]
    for k in ("signs", "doctor", "care"): yield from c[k]


def test_every_card_is_a_photo_model_class_without_its_own_condition_card():
    classes = set(json.loads((A / "cv/big.json").read_text())["classes"]); own = set(json.loads((A / "prompts/condition_cards.json").read_text())["cards"])
    strings = (REPO / "android/app/src/main/res/values/strings.xml").read_text()
    for k, c in CARDS.items():
        assert k in classes and k not in own, k
        assert f'name="leaf_{k}"' in strings, k
        assert c["group"] in {"rash", "infection", "spots"}, k


def test_three_languages_in_their_own_script():
    for k, c in CARDS.items():
        for t in texts(c):
            assert t["en"] and t["hi"] and t["kn"], k
            assert re.search("[ऀ-ॿ]", t["hi"]) and re.search("[ಀ-೿]", t["kn"]), (k, t["en"])


def test_no_prescription_medicines_or_doses_and_doctor_advice_present():
    for k, c in CARDS.items():
        assert len(c["signs"]) >= 3 and len(c["doctor"]) >= 3 and len(c["care"]) >= 2 and c["sources"], k
        for t in texts(c):
            low = t["en"].lower()
            assert not DOSE.search(t["en"]), (k, t["en"])
            assert not [r for r in RX if re.search(rf"\b{re.escape(r)}\b", low)], (k, t["en"])


def test_emergency_lines_are_marked_in_every_language():
    """Emergency advice is shown in the urgent colour (Library.kt LeafBody keys on the English prefix); the translations must say it too."""
    n = 0
    for k, c in CARDS.items():
        for t in c["doctor"]:
            if t["en"].startswith("EMERGENCY"):
                n += 1; assert t["hi"].startswith("आपातकाल") and t["kn"].startswith("ತುರ್ತು"), (k, t["en"])
    assert n >= 6
