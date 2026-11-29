import numpy as np

from ml.cv.concepts import auroc, names


def test_names_merge_and_dedupe():
    assert names("Erythema, Pigmented, Plaque") == ["hyperpigmented", "plaque", "redness"]
    assert names("Pigmented,Brown (Hyperpigmentation)") == ["hyperpigmented"] and names("White (Hypopigmentation)") == ["hypopigmented"] and names(float("nan")) == []


def test_auroc():
    y = np.array([0, 0, 1, 1]); assert auroc(y, np.array([1, 2, 3, 4])) == 1 and auroc(y, np.array([4, 3, 2, 1])) == 0 and auroc(y, np.ones(4)) == .5
