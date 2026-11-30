"""On-device ensemble (plan_v5 §2.4): mean probability of the champion and a wider model, on the champion's classes, same rows; judged by the same ladder plus the plan's own gate
(≥ +1 pt top-3 AND better NLL than the best single student). Equal weights: nothing is tuned.  python -m ml.cv.ensemble_v5 v4b0 v5b0"""
import json
import sys

import numpy as np
import pandas as pd

from ml.common.paths import PROCESSED, REPORTS, report_meta
from ml.cv.ladder_v5 import lesion
from ml.eval import scorecard as sc

P = PROCESSED / "v5" / "preds"


def main(champ, other):
    from ml.cv.train_v4 import OUT
    cc = json.loads((REPORTS / "v4" / f"classes_{champ}.json").read_text()); C = cc["classes"]; cj = json.loads((OUT / "classes.json").read_text()); cl = cj["classes"]; M = np.zeros((len(cl), len(C)))
    for i, c in enumerate(cl): M[i, C.index(cj["to_champion"][c])] = 1
    old, new, one = {}, {}, {}
    for s in ("india_val", "val", "fitz_val", "isic_val"):
        a = pd.read_csv(P / champ / f"{s}.csv", low_memory=False).drop_duplicates("img").set_index("img"); b = pd.read_csv(P / other / f"{s}.csv", low_memory=False).drop_duplicates("img").set_index("img"); ix = [i for i in a.index if i in b.index]; a, b = a.loc[ix].reset_index(), b.loc[ix].reset_index()
        pa = a[[f"p_{c}" for c in C]].to_numpy(float); pa /= pa.sum(1, keepdims=True); pb = b[[f"p_{c}" for c in cl]].to_numpy(float) @ M; pb /= pb.sum(1, keepdims=True); base = a[["img", "case_id", "y", "tone", "source"]].copy()
        if s == "isic_val": base["y"] = [cj["to_champion"].get(q, q) if q not in C else q for q in base.y]
        mk = lambda p: sc.load(base.assign(**{f"p_{c}": p[:, i] for i, c in enumerate(C)}), cc); old[s], new[s], one[s] = mk(pa), mk((pa + pb) / 2), mk(pb)
        if s == "val":
            m = (base.source == "scin").values; cut = lambda p: sc.load(base[m].reset_index(drop=True).assign(**{f"p_{c}": p[m][:, i] for i, c in enumerate(C)}), cc); old["scin_val"], new["scin_val"], one["scin_val"] = cut(pa), cut((pa + pb) / 2), cut(pb)
    li = {k: v for k, v in old.items() if k != "isic_val"}; r = sc.ladder(li, {k: new[k] for k in li}, fixtures_under_triage=0, parity_ok=True, latency_ok=None); sm = lambda L: {m: round(sc.score(L)[m]["value"], 4) for m in ("leaf_top1", "leaf_top3", "group_top1", "nll")}
    r["table"] = {s: {"champion": sm(old[s]), "other": sm(one[s]), "ensemble": sm(new[s])} for s in li}; L = {}
    for s, m in [("isic_val", None)] + [(f"val_{t}", t) for t in ("unknown",)]:
        k = "isic_val" if m is None else "val"; w = np.ones(len(old[k]["y"]), bool) if m is None else (old[k]["d"].tone == m).values; L[s] = {n: lesion(x[k]["d"][w], x[k]["P"][w], C, x[k]["d"].case_id.values[w]) for n, x in (("champion", old), ("other", one), ("ensemble", new))}
    r["lesion_auroc"] = L; t = r["table"]["india_val"]; best = max(t["champion"]["leaf_top3"], t["other"]["leaf_top3"]); r["plan_gate_plus1_and_nll"] = bool(t["ensemble"]["leaf_top3"] >= best + .01 and t["ensemble"]["nll"] < min(t["champion"]["nll"], t["other"]["nll"]))
    r["V5_lesion_ok"] = all(v["ensemble"]["auroc"] >= v["champion"]["auroc"] for v in L.values()); (REPORTS / "v5" / f"ensemble_{champ}_{other}.json").write_text(json.dumps({**report_meta(), **r}, indent=1))
    print(json.dumps({k: r[k] for k in ("items", "not_measured", "india_val_top3", "india_val_group", "suspicious_recall_p15", "suspicious_newly_missed", "tone_gap_top3", "continuity_top3", "plan_gate_plus1_and_nll", "V5_lesion_ok")}, indent=1)); [print(s, v) for s, v in r["table"].items()]; [print(s, {n: (round(x["auroc"], 3), round(x["flagged_p15_malignant"], 3), round(x["flagged_p15_benign"], 3)) for n, x in v.items()}) for s, v in L.items()]


if __name__ == "__main__":
    main(*sys.argv[1:3])
