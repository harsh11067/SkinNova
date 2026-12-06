"""V7-P-map / V7-P-eval (docs/rules.md). Pure functions only: no PASSION image or label file is needed."""
import numpy as np
import pandas as pd
import pytest

from ml.data.passion import CATS, cat_probs, score, soft_label
from ml.data.taxonomy_v3 import GROUP_OF, GROUPS


def test_labels_as_written():
    assert soft_label("Eczema", 0) == {"eczema_atopic": 1.0} and soft_label("Scabies", 0) == {"scabies": 1.0}
    f = soft_label("Fungal", 0); assert f["tinea"] == 0.7 and abs(sum(f.values()) - 1) < 1e-9
    assert set(f) == set(GROUPS["fungal"]) and all(abs(v - 0.3 / 4) < 1e-9 for k, v in f.items() if k != "tinea")


@pytest.mark.parametrize("c,i", [("Others", 0), ("Others", 1), ("Eczema", 1), ("Fungal", 1), ("Scabies", 1)])
def test_others_and_impetigo_never_train(c, i):
    assert soft_label(c, i) is None


def test_unknown_condition_is_an_error():
    with pytest.raises(ValueError): soft_label("Acne", 0)


def test_four_way_sums_groups_and_other_classes_join_their_group():
    cl = ["tinea", "other_fungal", "eczema_atopic", "other_eczema", "scabies", "insect_bite", "acne"]; grp = {c: GROUP_OF.get(c, c.replace("other_", "")) for c in cl}
    P = np.eye(len(cl)); Q = cat_probs(P, cl, grp)
    assert [CATS[i] for i in Q.argmax(1)] == ["Fungal", "Fungal", "Eczema", "Eczema", "Scabies", "Others", "Others"]
    assert np.allclose(Q.sum(1), 1)


def test_score_counts_subjects_and_balances_categories():
    d = pd.DataFrame({"subject_id": ["a", "a", "b", "c", "d"], "cat": ["Fungal", "Fungal", "Eczema", "Scabies", "Others"], "tone": ["fitz_5_6"] * 5, "impetig": [0, 0, 0, 1, 1]})
    Q = np.eye(4)[[0, 1, 1, 2, 0]]; r = score(Q, d, nb=50)
    assert r["n_subjects"] == 4 and r["accuracy"] == 3 / 5 and abs(r["balanced_accuracy"] - (0.5 + 1 + 1 + 0) / 4) < 1e-9
