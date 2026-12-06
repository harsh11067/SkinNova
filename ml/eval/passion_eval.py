"""V7-P-eval: a model's 4-way PASSION score (Fungal / Eczema / Scabies / Others) on passion_val (information) or passion_test (once per candidate).

  python -m ml.eval.passion_eval --tag _v4b0 [--tag _t_dinov2b,_t_monet] [--split passion_test]
Several tags = equal-weight mean of their temperature-scaled probabilities (as the large pair). Temperature: the ladder's or compare_v4's for that tag, else 1 (stated).
Writes reports/v7/passion_<tags>_<split>.json: metrics only (no ids, no images, ND-passion).
"""
import argparse
import json

import numpy as np
import pandas as pd
import torch

from ml.common.paths import REPORTS, SPLITS, report_meta
from ml.cv.compare_v4 import load_v4
from ml.cv.train_v4 import logits
from ml.data.passion import cat_probs, score

OUT = REPORTS / "v7"


def temperature(tag):
    for f in (REPORTS / "v5" / f"ladder{tag}.json", REPORTS / "v4" / f"compare{tag}.json"):
        if f.exists():
            return float(json.loads(f.read_text())["temperature"]), str(f.relative_to(REPORTS.parent))
    return 1.0, "none (T = 1)"


def main():
    a = argparse.ArgumentParser(); a.add_argument("--tag", required=True); a.add_argument("--split", default="passion_val", choices=["passion_val", "passion_test"]); a = a.parse_args()
    tags = a.tag.split(","); OUT.mkdir(parents=True, exist_ok=True); name = "+".join(t.strip("_") for t in tags); f = OUT / f"passion_{name}_{a.split}.json"
    if a.split == "passion_test" and f.exists():
        raise SystemExit(f"{f} exists: passion_test runs once per candidate (V7-P-eval)")
    d = pd.read_csv(SPLITS / "v4" / f"{a.split}_all.csv", dtype={"subject_id": str, "fitzpatrick": str}); Q, info = 0, {}
    for t in tags:
        m, k = load_v4(t); T, src = temperature(t); cj = json.loads((REPORTS / "v4" / "classes_v4b0.json").read_text()) if len(k["classes"]) == 35 else json.loads((SPLITS / "v4" / "classes.json").read_text())
        assert cj["classes"] == list(k["classes"]); L = logits(m, d, k["size"], mean=k["mean"], std=k["std"], views=("id", "h"))
        P = (L / T).softmax(1).numpy().astype(np.float64); Q = Q + cat_probs(P, list(k["classes"]), cj["group"]) / len(tags); info[t] = {"temperature": T, "temperature_from": src, "classes": len(k["classes"])}
        del m; torch.cuda.empty_cache()
    r = {**report_meta(), "rule": "V7-P-eval", "split": a.split, "models": info, **score(Q, d)}
    f.write_text(json.dumps(r, indent=1)); print(json.dumps({x: r[x] for x in ("accuracy", "accuracy_ci95", "balanced_accuracy", "balanced_ci95", "per_category_recall")}, indent=1))


if __name__ == "__main__":
    main()
