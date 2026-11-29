import json

import pytest

from ml.common.paths import REPO
from ml.common.schema import TIER_RANK
from ml.eval.redflags import class_floor, evaluate, resolve_tier

FILE = REPO / "tests/fixtures/incidents.json"
KEYS = {"id", "date", "source", "expected_min_tier", "answers", "cv", "root_cause", "fix", "closed"}


def final_tier(i):
    from ml.tests.test_safety import LABELS
    return resolve_tier(None, evaluate(i["answers"], i["cv"], LABELS).tier, class_floor(i["cv"], LABELS))


def check(d):
    ids = [i["id"] for i in d["incidents"]]; assert d["schema"] == 1 and len(ids) == len(set(ids)), "duplicate incident id"
    for i in d["incidents"]:
        assert set(i) == KEYS and i["expected_min_tier"] in ("HIGH", "URGENT"), f"malformed incident {i.get('id')}"
        assert TIER_RANK[final_tier(i)] >= TIER_RANK[i["expected_min_tier"]], f"incident {i['id']} is back"


def test_every_recorded_incident_still_passes(): check(json.loads(FILE.read_text()))


def synthetic(**k):                                        # the real file may be empty: prove the checker itself on a known red-flag case
    c = next(x for x in json.loads((REPO / "tests/fixtures/redflag_v2_cases.json").read_text()) if x["id"] == "r9_fires")
    return {"schema": 1, "incidents": [{"id": "syn", "date": "", "source": "", "expected_min_tier": "URGENT", "answers": c["answers"], "cv": c["cv"], "root_cause": "", "fix": "", "closed": True, **k}]}


def test_checker_accepts_a_safe_case(): check(synthetic())


def test_checker_catches_a_regression_and_bad_entries():
    d = synthetic(); d["incidents"][0]["answers"] = {**d["incidents"][0]["answers"], "safety": []}
    with pytest.raises(AssertionError, match="is back"): check(d)
    with pytest.raises(AssertionError, match="malformed"): check(synthetic(expected_min_tier="LOW"))
    d = synthetic(); d["incidents"] *= 2
    with pytest.raises(AssertionError, match="duplicate"): check(d)
