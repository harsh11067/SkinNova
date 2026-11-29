import numpy as np
import pandas as pd
import pytest
from PIL import Image

from ml.eval.error_audit import errors, quality, summarise

IT = {i: {"id": i, "y": "tinea", "top3": ["eczema_atopic", "tinea", "psoriasis"]} for i in range(4)}


def test_only_errors_are_sampled_and_reproducible():
    d = pd.DataFrame({"p_a": [.9, .2, .6], "p_b": [.1, .8, .4], "y": ["a", "a", "b"]}); e = errors(d, 300); assert sorted(e.y + e.said) == ["ab", "ba"] and errors(d, 1).equals(errors(d, 1))


def test_report_needs_a_labeller_and_valid_tags():
    for t in ({"tags": {"0": "A"}}, {"labeller_role": "LLM", "tags": {"0": "A"}}, {"labeller_role": "doctor", "tags": {"0": "Z"}}, {"labeller_role": "doctor", "tags": {"99": "A"}}):
        with pytest.raises(ValueError): summarise(t, IT)


def test_incomplete_or_tied_audit_names_no_investment():
    r = lambda g: summarise({"labeller_role": "dermatologist", "tags": g}, IT)
    a = r({"0": "A", "1": "A"}); assert a["untagged"] == 2 and a["next_investment"] is None
    assert r({"0": "A", "1": "A", "2": "Q", "3": "Q"})["next_investment"] is None
    f = r({"0": "A", "1": "A", "2": "A", "3": "Q"}); assert "hard pairs" in f["next_investment"] and f["look_alike_pairs"] == {"tinea → eczema_atopic": 3}


def test_quality_flags(tmp_path):
    n = np.random.default_rng(0).integers(0, 255, (600, 600, 3), np.uint8); Image.fromarray(n).save(tmp_path / "a.png"); assert quality(tmp_path / "a.png") == []
    Image.new("RGB", (200, 200), (5, 5, 5)).save(tmp_path / "b.png"); assert set(quality(tmp_path / "b.png")) == {"blurred", "dark", "tiny"}
