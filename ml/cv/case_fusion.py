"""Case-level input (plan_v5 §2.5, rule V5-case): photos of the same subject + body part (the diagnosis is never used to form cases); mean of log-probabilities over 2–3 photos.
  python -m ml.cv.case_fusion data/processed/v5/preds/v4b0/india_val.csv v4b0"""
import json
import sys

import numpy as np
import pandas as pd

from ml.common.paths import REPORTS, SPLITS, report_meta
from ml.eval.scorecard import ci


def main(csv, tag):
    d = pd.read_csv(csv, low_memory=False)
    if "body_part" not in d: d = d.merge(pd.read_csv(SPLITS / "v4" / "india_val.csv", usecols=["img", "body_part"]), on="img")
    P = d[[c for c in d if c.startswith("p_")]]; cl = [c[2:] for c in P]; L = np.log(np.clip(P.values, 1e-7, 1)); y = np.array([cl.index(k) for k in d.y]); rows = []
    for (s, b), ix in d.groupby(["case_id", "body_part"]).indices.items():
        if len(ix) < 2: continue
        ix = ix[:3]; f = L[ix].mean(0); t = np.argsort(-f)[:3]; one = [int(y[i] in np.argsort(-L[i])[:3]) for i in ix]; o1 = [int(y[i] == L[i].argmax()) for i in ix]; same = len(set(y[ix])) == 1
        rows.append({"case": s, "n": len(ix), "same_dx": same, "fused3": float(np.mean([y[i] in t for i in ix])), "fused1": float(np.mean([y[i] == t[0] for i in ix])), "mean1photo3": float(np.mean(one)), "mean1photo1": float(np.mean(o1)), "first3": one[0], "best3": max(one)})
    r = pd.DataFrame(rows); c = pd.factorize(r.case)[0]; out = {"multi_photo_cases": len(r), "cases_with_one_diagnosis": int(r.same_dx.sum())}
    for k, a, b in (("top3_fused_minus_one_photo", "fused3", "mean1photo3"), ("top1_fused_minus_one_photo", "fused1", "mean1photo1"), ("top3_fused_minus_best_single_oracle", "fused3", "best3")): out[k] = {"one": float(r[b].mean()), "fused": float(r[a].mean()), "gain": ci(r[a].values - r[b].values, c)}
    out["gate_plus2_pass"] = bool(out["top3_fused_minus_one_photo"]["gain"]["value"] >= .02); (REPORTS / "v5" / f"case_fusion_{tag}.json").write_text(json.dumps({**report_meta(), "rule": "V5-case", **out}, indent=1)); print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:3])
