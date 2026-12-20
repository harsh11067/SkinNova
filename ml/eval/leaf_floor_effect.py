"""Effect of the class-by-class floor (ml/eval/leaf_floors.py) on validation photos, for the default photo model (SkinNova Advanced).

Photo-only view: the floor the photo sets (answers can only raise it further). Validation sets only (rule: tune on val).
  - how often the folded key "other" leads today (the owner's "every analysis leads to Other"),
  - the photo floor before and after,
  - every photo whose floor goes down or up, by true class, and how many of them are truly serious (floor HIGH: suspicious, blistering,
    purpura, drug rash). The bar set before measuring was zero lowered everywhere.

  python -m ml.eval.leaf_floor_effect      # writes reports/v8/leaf_floor_effect.json
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from ml.common.paths import REPO, report_meta
from ml.common.schema import TIER_RANK, load_labels
from ml.eval import redflags as rf
from ml.eval.big_judge import temper

D = REPO / "data"
ASSETS = REPO / "android/app/src/main/assets"
SETS = ["india_val", "val", "fitz_val", "isic_val"]


def main() -> None:
    labels = load_labels(); floors = json.loads((ASSETS / "safety/leaf_floors.json").read_text())
    pair = json.loads((ASSETS / "cv/pair.json").read_text()); classes = pair["classes"]
    names = {"big_dinov2b_int8.tflite": "dinov2b", "big_dinov2b48_int8.tflite": "dinov2b48"}
    out = {"rule": "leaf floor (ml/eval/leaf_floors.py)", "model": "SkinNova Advanced (DINOv2 pair, app blend)", "sets": {}}
    for s in SETS:
        ps, imgs = [], None
        for m in pair["models"]:
            z = np.load(D / f"processed/v6/big/{names[m['file']]}_{s}.npz", allow_pickle=False)
            if imgs is None: imgs = [str(x) for x in z["img"]]
            assert [str(x) for x in z["img"]] == imgs
            ps.append(temper(z["P"], m["temperature"]))
        P = np.mean(ps, axis=0)   # the app's BigMath.blend: plain mean of the tempered members
        truth = pd.read_csv(D / f"splits/v4/{s}.csv", usecols=["img", "cls"]).set_index("img").cls.reindex(imgs).tolist()
        lead_other, before, after, lowered, raised, shown = 0, Counter(), Counter(), Counter(), Counter(), 0
        for row, y in zip(P, truth):
            leaves = [{"key": c, "p": float(p)} for c, p in zip(classes, row)]
            old = {}
            for x in leaves: old[floors["old"][x["key"]]] = old.get(floors["old"][x["key"]], 0.0) + x["p"]
            cv = sorted(({"key": k, "p": p} for k, p in old.items()), key=lambda t: -t["p"])
            a, b = rf.class_floor(cv, labels), rf.class_floor(cv, labels, leaves, floors)
            before[a] += 1; after[b] += 1
            if cv[0]["key"] == "other":
                lead_other += 1
                top = max((x for x in leaves if floors["old"][x["key"]] == "other"), key=lambda t: t["p"])
                shown += top["p"] >= floors["p"]
            if TIER_RANK[b] < TIER_RANK[a]: lowered[y] += 1
            if TIER_RANK[b] > TIER_RANK[a]: raised[y] += 1
        n = len(imgs)
        high_true = sorted(k for k, v in floors["floor"].items() if v == "HIGH")
        out["sets"][s] = {"n": n, "other_leads": round(lead_other / n, 3), "other_leads_named_instead": round(shown / max(lead_other, 1), 3),
                          "floor_before": dict(before), "floor_after": dict(after), "lowered_by_true_class": dict(lowered.most_common()),
                          "raised_by_true_class": dict(raised.most_common()), "lowered_true_high": sum(lowered[k] for k in high_true),
                          "raised_true_high": sum(raised[k] for k in high_true), "n_true_high": sum(t in high_true for t in truth)}
        print(s, n, "other leads", out["sets"][s]["other_leads"], "before", dict(before), "after", dict(after), "lowered HIGH-floor truth", out["sets"][s]["lowered_true_high"])
    # pre-set bar was zero everywhere; it is not met on "val" (8 of 1,209). Reported as measured, decision in docs/decisions.md (2026-12-20).
    out["zero_high_truth_lowered_everywhere"] = all(v["lowered_true_high"] == 0 for v in out["sets"].values())
    out["high_truth_raised_minus_lowered"] = {k: v["raised_true_high"] - v["lowered_true_high"] for k, v in out["sets"].items()}
    out.update(report_meta())
    f = REPO / "reports/v8/leaf_floor_effect.json"; f.write_text(json.dumps(out, indent=1) + "\n"); print(f.relative_to(REPO), out["high_truth_raised_minus_lowered"], "zero lowered everywhere:", out["zero_high_truth_lowered_everywhere"])


if __name__ == "__main__":
    main()
