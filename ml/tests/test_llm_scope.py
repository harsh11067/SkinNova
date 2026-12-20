"""LLM-SCOPE twin: the same cases run in JUnit (SharedFixtureTest.llmScopeCases)."""
import json
from pathlib import Path

import numpy as np

from ml.eval.llm_scope import TRAINED, covers, rollup, stats

R = Path(__file__).resolve().parents[2]
CASES = json.loads((R / "tests/fixtures/llm_scope_cases.json").read_text())


def test_cases():
    for c in CASES["cases"]:
        assert covers(c["cv"], c["leaves"], CASES["old"]) is c["covers"], c["id"]


def test_trained_is_labels_minus_other():
    keys = [c["key"] for c in json.loads((R / "android/app/src/main/assets/labels.json").read_text())["classes"]]
    assert set(TRAINED) == set(keys) - {"other"} and len(TRAINED) == 10


def test_trained_matches_kotlin():
    src = (R / "android/app/src/main/java/com/skinnova/app/ml/AnalysisPipeline.kt").read_text()
    line = next(l for l in src.splitlines() if "val LLM_TRAINED" in l)
    assert set(TRAINED) == set(x.strip(' "') for x in line.split("setOf(")[1].rstrip(") ").split(","))


def test_rollup_and_stats():
    cl = ["tinea", "candidiasis", "urticaria"]; old = {"tinea": "tinea", "candidiasis": "other", "urticaria": "other"}; cats = ["tinea", "other"]
    P = np.array([[.7, .2, .1], [.4, .35, .25], [.1, .1, .8]])
    assert np.allclose(rollup(P, cl, old, cats), [[.7, .3], [.4, .6], [.1, .9]])
    s = stats(P, np.array([0, 1, 2]), cl, old, cats)
    assert s["n_writes"] == 1 and s["top1_in_scope"] == 1.0 and s["top1_out_of_scope"] == 0.5
