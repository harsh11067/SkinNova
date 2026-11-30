"""CV1 and safety figures for a teacher from the logits it saved (no GPU, no test set).  .venv/bin/python -m ml.eval.teacher_cv1 --npz <file> --split v4_run1 --name v4_dinov2b -> reports/v6/teacher_<name>.json
The teacher's file holds the mean of two views; temperature is fitted on `val`. Compared photo by photo with the app model v4b0 (four views) with a patient bootstrap."""
import argparse, hashlib, json
from pathlib import Path
import numpy as np, pandas as pd, torch
from ml.cv.compare_v4 import blocks, fit_T, leaf_metrics
from ml.eval.scorecard import ci
R = Path(__file__).resolve().parents[2]
def main():
    a = argparse.ArgumentParser(); a.add_argument("--npz", required=True); a.add_argument("--split", required=True); a.add_argument("--name", required=True); a = a.parse_args()
    z = np.load(a.npz, allow_pickle=False); c = json.loads((R / f"data/splits/{a.split}/classes.json").read_text()); cl = c["classes"]; assert list(z["classes"]) == cl, "other classes"
    base = json.loads((R / "reports/v4/compare_v2_base.json").read_text()); oc = json.loads((R / "android/app/src/main/assets/labels.json").read_text())["classes"]; oc = [x["key"] for x in oc]
    groups = sorted(set(c["group"].values())); G = np.array([[c["group"][x] == g for g in groups] for x in cl], float); M = np.zeros((len(cl), len(oc)))
    for i, x in enumerate(cl): M[i, oc.index(c["old"][x])] = 1
    S, L = {}, {}
    for s in ("val", "india_val"):
        d = pd.read_csv(R / f"data/splits/{a.split}/{s}.csv", low_memory=False); assert list(d.img) == list(z[f"img_{s}"]), s; S[s] = d; L[s] = torch.tensor(z[f"L_{s}"].astype(np.float32)); assert torch.isfinite(L[s]).all()
    T = fit_T(L["val"], [cl.index(x) for x in S["val"].cls]); P = {s: (l / T).softmax(1).numpy().astype(np.float64) for s, l in L.items()}
    new = {s: blocks(P[s] @ M, S[s], oc) for s in S}; leaf = {s: leaf_metrics(P[s], S[s], c, cl, groups, G) for s in S}; gain = new["india_val"]["all"]["top3"] - base["india_val"]["all"]["top3"]
    out = {"npz_sha256": hashlib.sha256(Path(a.npz).read_bytes()).hexdigest(), "temperature": T, "CV1_india_top3_gain_vs_v2": gain, "CV1_distil": bool(gain >= 0.08), "leaf": leaf, "suspicious_recall_p15_val": [base["val"]["all"]["suspicious_recall_p15"], new["val"]["all"]["suspicious_recall_p15"]],
           "flagged_nonsuspicious_val": new["val"]["all"]["flagged_p15_nonsuspicious"], "old_mapping": {s: new[s]["all"] for s in new}}
    b = pd.read_csv(R / "data/processed/v5/preds/v4b0/india_val.csv", low_memory=False).set_index("img").loc[S["india_val"].img]; BP = b[[f"p_{x}" for x in cl]].values if set(f"p_{x}" for x in cl) <= set(b.columns) else None
    if BP is not None:
        y = np.array([cl.index(x) for x in S["india_val"].cls]); assert (b.y.values == S["india_val"].cls.values).all(); case = pd.factorize(b.case_id)[0]; h = lambda Q, k: (np.argsort(-Q, 1)[:, :k] == y[:, None]).any(1).astype(float); g = lambda Q: ((Q @ G).argmax(1) == G[y].argmax(1)).astype(float)
        out["paired_vs_v4b0"] = {n: ci(f(P["india_val"]) - f(BP), case) for n, f in (("top1", lambda q: h(q, 1)), ("top3", lambda q: h(q, 3)), ("family", g))}
        fst = b["fst"].astype(str) if "fst" in b else None
        if fst is not None: out["top3_by_tone"] = {t: {"n": int((fst == t).sum()), "v4b0": float(h(BP, 3)[fst == t].mean()), "teacher": float(h(P["india_val"], 3)[fst == t].mean())} for t in sorted(fst.unique()) if (fst == t).sum() >= 20}
    p = R / f"reports/v6/teacher_{a.name}.json"; p.parent.mkdir(exist_ok=True); p.write_text(json.dumps(out, indent=1)); print(json.dumps({k: v for k, v in out.items() if k != "old_mapping"}, indent=0))
if __name__ == "__main__": main()
