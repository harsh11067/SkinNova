"""How many Indian photos can be answered at >= 82 % correct? Cross-fitted by patient on india_val only (threshold chosen on 4/5 of patients, scored on the other 1/5). No test set.
.venv/bin/python -m ml.eval.selective_v6 -> reports/v6/selective.json"""
import json
from pathlib import Path
import numpy as np, pandas as pd
R = Path(__file__).resolve().parents[2]; TARGET = 0.82
def main():
    cc = json.loads((R / "reports/v4/classes_v4b0.json").read_text()); C = cc["classes"]; cj = json.loads((R / "data/splits/v4/classes.json").read_text()); cl = cj["classes"]
    M = np.zeros((len(cl), len(C)))
    for i, c in enumerate(cl): M[i, C.index(cj["to_champion"][c])] = 1
    rd = lambda n: pd.read_csv(R / f"data/processed/v5/preds/{n}/india_val.csv", low_memory=False).set_index("img")
    a = rd("v4b0"); y = np.array([C.index(v) for v in a.y]); case = pd.factorize(a.case_id)[0]
    pa = a[[f"p_{c}" for c in C]].values; pc = rd("v5c").loc[a.index][[f"p_{c}" for c in cl]].values @ M; n = lambda p: p / p.sum(1, keepdims=True); pa, pc = n(pa), n(pc)
    gs = sorted(set(cc["group"].values())); G = np.array([[cc["group"][c] == g for g in gs] for c in C], float)
    out = {"target": TARGET, "n": int(len(y)), "patients": int(case.max() + 1)}; rng = np.random.default_rng(3407)
    for name, P in (("v4b0", pa), ("v4b0+v5c", (pa + pc) / 2)):
        for lev, Q, t, k in (("condition_top1", P, y, 1), ("family_top1", P @ G, G[y].argmax(1), 1), ("condition_top3", P, y, 3)):
            hit = (np.argsort(-Q, 1)[:, :k] == t[:, None]).any(1); conf = -np.sort(-Q, 1)[:, :k].sum(1); cov, acc = [], []
            for rep in range(20):                                            # 20 random patient splits: one split alone moves by several points
                f = rng.integers(0, 5, case.max() + 1)[case]; ans = np.zeros(len(y), bool)
                for j in range(5):
                    tr = f != j; o = np.argsort(-conf[tr]); cum = np.cumsum(hit[tr][o]) / np.arange(1, tr.sum() + 1); ok = np.where((cum >= TARGET) & (np.arange(tr.sum()) >= 29))[0]
                    if len(ok): ans[~tr] = conf[~tr] >= conf[tr][o][ok[-1]]
                cov.append(ans.mean()); acc.append(hit[ans].mean() if ans.any() else np.nan)
            out[f"{name}|{lev}"] = {"overall": float(hit.mean()), "coverage_at_target": float(np.mean(cov)), "held_out_accuracy": float(np.nanmean(acc)), "coverage_range": [float(min(cov)), float(max(cov))]}
    p = R / "reports/v6/selective.json"; p.parent.mkdir(exist_ok=True); p.write_text(json.dumps(out, indent=1))
    for k, v in out.items(): print(k, v)
if __name__ == "__main__": main()
