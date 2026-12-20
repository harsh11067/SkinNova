"""LLM-SCOPE (owner 2026-12-21): the fine-tuned Gemma writes the explanation only when the photo model's closest match is one of
the 10 named conditions it was trained on. Anything else ("other" leads, or the photo model's own top class folds into "other")
gets the app's own analysis, at once, and Gemma stays quiet. Twin of AnalysisPipeline.llmCovers (tests/fixtures/llm_scope_cases.json).

The report says how often Gemma would write on the validation sets and how often the photo model is right inside and outside
that scope. Validation sets only; india_test is not read.

  .venv/bin/python -m ml.eval.llm_scope   -> reports/v8/llm_scope.json
"""
from __future__ import annotations

import json

import numpy as np

# the 11 categories of the Gemma fine-tune (assets/labels.json) minus "other"
TRAINED = ("eczema_atopic", "contact_dermatitis", "seborrheic_dermatitis", "tinea", "scabies", "acne", "psoriasis", "vitiligo",
           "benign_lesion", "suspicious_lesion")
REPORT = "reports/v8/llm_scope.json"


def _top(scores: dict[str, float]) -> str:
    """Highest score; on a tie the first one listed (Kotlin maxByOrNull)."""
    best = None
    for k, p in scores.items():
        if best is None or p > scores[best]: best = k
    return best


def covers(cv: dict[str, float], leaves: dict[str, float], old: dict[str, str]) -> bool:
    """cv: the 11-category scores; leaves: the photo model's own classes (may be empty); old: class -> category it folds into.
    True when the top category is a trained one and, when the classes are known, the top class folds into a trained one too."""
    if not cv: return False
    if _top(cv) not in TRAINED: return False
    if not leaves or not old: return True
    return old.get(_top(leaves)) in TRAINED


def rollup(P: np.ndarray, classes: list[str], old: dict[str, str], cats: list[str]) -> np.ndarray:
    """Photo-model probabilities over its classes -> the 11 categories (the app's V4View.oldScores)."""
    M = np.zeros((len(classes), len(cats))); M[np.arange(len(classes)), [cats.index(old[c]) for c in classes]] = 1
    return P @ M


def stats(P: np.ndarray, y: np.ndarray, classes: list[str], old: dict[str, str], cats: list[str]) -> dict:
    Q = rollup(P, classes, old, cats)
    k = np.array([covers(dict(zip(cats, q)), dict(zip(classes, p)), old) for p, q in zip(P, Q)])
    top1 = P.argmax(1) == y; top3 = (np.argsort(-P, 1, kind="stable")[:, :3] == y[:, None]).any(1)
    cat_y = np.array([cats.index(old[classes[i]]) for i in y]); cat1 = Q.argmax(1) == cat_y
    f = lambda v, m: None if m.sum() == 0 else round(float(v[m].mean()), 4)
    return {"n": int(len(y)), "gemma_writes": round(float(k.mean()), 4), "n_writes": int(k.sum()),
            "top1_in_scope": f(top1, k), "top1_out_of_scope": f(top1, ~k), "top3_in_scope": f(top3, k), "top3_out_of_scope": f(top3, ~k),
            "category_right_when_writing": f(cat1, k),
            "truth_is_trained_when_writing": f(np.isin(cat_y, [i for i, c in enumerate(cats) if c in TRAINED]), k)}


def main(argv=None):
    import pandas as pd
    from ml.common.paths import report_meta
    from ml.eval.big_judge import D, R, SETS, blend, load_model, temper
    labels = json.loads((R / "android/app/src/main/assets/labels.json").read_text())
    cats = [c["key"] for c in labels["classes"]]
    if set(cats) - {"other"} != set(TRAINED): raise ValueError("labels.json categories changed: update TRAINED (and the Kotlin twin)")
    old = json.loads((R / "android/app/src/main/assets/safety/leaf_floors.json").read_text())["old"]
    lad = json.loads((R / "reports/v8/v8pair_ladder.json").read_text()); ms = lad["members"]; T = lad["temperature"]
    C = json.loads((R / "reports/v4/classes_v4b0.json").read_text())["classes"]; pc = [f"p_{c}" for c in C]
    if set(C) != set(old): raise ValueError("leaf_floors.json does not list the photo model's classes")
    raw = {}
    for m in ms:
        sets, h = load_model(m)
        if h != lad["files_sha256"][m]: raise ValueError(f"{m}: cached predictions come from another file")
        raw[m] = {s: (i, temper(p, T[m])) for s, (i, p) in sets.items()}
    out = {"rule": "LLM-SCOPE", **report_meta(dataset_rev="v4", model_sha=",".join(f"{m}:{lad['files_sha256'][m]}" for m in ms) + ",v4b0:scorecard CSVs"),
           "trained": list(TRAINED), "advanced_pair": {}, "compact": {}}
    for s in SETS:
        im, P = blend([raw[m][s] for m in ms])
        champ = pd.read_csv(D / f"data/processed/v5/preds/v4b0/{s}.csv", low_memory=False).drop_duplicates("img").set_index("img").loc[im]
        y = np.array([C.index(v) for v in champ.y])
        out["advanced_pair"][s] = stats(P, y, C, old, cats)
        out["compact"][s] = stats(champ[pc].to_numpy(np.float64), y, C, old, cats)
    (R / REPORT).write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({k: out[k] for k in ("advanced_pair", "compact")}, indent=1))


if __name__ == "__main__":
    main()
