"""Hazard H22: what the old-key view does to tiers (answers empty = image-only floor). v2 vs v4 on the same val images, rules untouched.
  python -m ml.eval.overtriage v4b0 → reports/v5/overtriage_<tag>.json"""
import json
import sys

import pandas as pd

from ml.common.paths import PROCESSED, REPORTS, SPLITS, report_meta
from ml.common.v4_view import old_scores
from ml.eval.redflags import class_floor, evaluate, resolve_tier
from ml.tests.test_safety import KEYS, LABELS

A = {"body_site": "arm", "duration": "lt_1w", "itch": 0, "pain": 0, "changing": "no", "bleeding_or_crusting": False, "fever_or_unwell": False, "others_affected": False, "new_product_or_exposure": False, "age_band": "18_39", "skin_tone": "fitz_3_4"}
tier = lambda s: resolve_tier(None, evaluate(A, s, LABELS).tier, class_floor(s, LABELS))


def v2_scores(d):
    from ml.cv.compare_v4 import CK, V; from ml.cv.eval_cv import load_model; from ml.cv.train_v4 import logits
    m, k = load_model(CK / "best.pt"); P = (logits(m.cuda(), d, 384, views=V) / k.get("temperature", 1.0)).softmax(1).numpy(); return [[{"key": c, "p": float(p)} for c, p in zip(k["classes"], r)] for r in P]


def main(tag):
    c = json.loads((SPLITS / "v4" / "classes.json").read_text()); out = {}
    for s in ("india_val", "val"):
        d = pd.read_csv(PROCESSED / "v5" / "preds" / tag / f"{s}.csv", low_memory=False); n = [old_scores({k: float(r[f"p_{k}"]) / t for k in c["classes"]}, c["old"], KEYS) for r, t in zip(d.to_dict("records"), d[[f"p_{k}" for k in c["classes"]]].sum(axis=1))]
        t = pd.DataFrame({"y": d.y, "v2": [tier(x) for x in v2_scores(d)], "v4": [tier(x) for x in n]}); home = t[t.y.isin(["acne", "eczema_atopic", "contact_dermatitis", "tinea", "benign_lesion"])]; sus = t[t.y == "suspicious_lesion"]
        out[s] = {"n": len(t), **{m: t[m].value_counts(normalize=True).round(4).to_dict() for m in ("v2", "v4")}, "LOW_floor_conditions": {"n": len(home), **{m: home[m].value_counts(normalize=True).round(4).to_dict() for m in ("v2", "v4")}},
                  "suspicious_rated_HIGH_or_more": {"n": len(sus), **{m: float(sus[m].isin(["HIGH", "URGENT"]).mean()) if len(sus) else None for m in ("v2", "v4")}, "v2_high_v4_lower": int((sus.v2.isin(["HIGH", "URGENT"]) & ~sus.v4.isin(["HIGH", "URGENT"])).sum()), "v4_high_v2_lower": int((~sus.v2.isin(["HIGH", "URGENT"]) & sus.v4.isin(["HIGH", "URGENT"])).sum())}}
    (REPORTS / "v5" / f"overtriage_{tag}.json").write_text(json.dumps({**report_meta(), **out}, indent=1)); print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
