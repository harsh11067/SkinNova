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
    # photo by photo against the app model, in ITS 35 classes (a 48-class teacher is summed into them, rule V5-ladder-map)
    cc = json.loads((R / "reports/v4/classes_v4b0.json").read_text()); C = cc["classes"]; K = np.zeros((len(cl), len(C)))
    for i, x in enumerate(cl): t = x if cl == C else c["to_champion"][x]; K[i, C.index(t if t in C else "other_skin")] = 1
    b = pd.read_csv(R / "data/processed/v5/preds/v4b0/india_val.csv", low_memory=False).set_index("img").loc[S["india_val"].img]; BP = b[[f"p_{x}" for x in C]].values; Q = P["india_val"] @ K; y = np.array([C.index(x) for x in b.y]); case = pd.factorize(b.case_id)[0]; g35 = sorted(set(cc["group"].values())); G35 = np.array([[cc["group"][x] == g for g in g35] for x in C], float)
    h = lambda q, k: (np.argsort(-q, 1)[:, :k] == y[:, None]).any(1).astype(float); g = lambda q: ((q @ G35).argmax(1) == G35[y].argmax(1)).astype(float); out["champion_classes"] = {n: {"top1": float(h(q, 1).mean()), "top3": float(h(q, 3).mean()), "family": float(g(q).mean())} for n, q in (("v4b0", BP), ("teacher", Q))}
    out["paired_vs_v4b0"] = {n: ci(f(Q) - f(BP), case) for n, f in (("top1", lambda q: h(q, 1)), ("top3", lambda q: h(q, 3)), ("family", g))}; tone = b["tone"].astype(str)
    out["top3_by_tone"] = {t: {"n": int((tone == t).sum()), "v4b0": float(h(BP, 3)[tone == t].mean()), "teacher": float(h(Q, 3)[tone == t].mean())} for t in sorted(tone.unique()) if (tone == t).sum() >= 20}
    p = R / f"reports/v6/teacher_{a.name}.json"; p.parent.mkdir(exist_ok=True); p.write_text(json.dumps(out, indent=1)); print(json.dumps({k: v for k, v in out.items() if k != "old_mapping"}, indent=0))
if __name__ == "__main__": main()
