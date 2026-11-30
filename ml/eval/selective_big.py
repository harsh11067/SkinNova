"""Target A of plan_v6 for the large models: on how many Indian photos can the answer be >= 82 % correct? Same cross-fitting by patient, seed and minimum as selective_v6. Validation only, information only:
it adopts nothing (V6-BIG and the ladder do) and the PyTorch teachers use two views, so the phone files can be a little lower.
CUDA_VISIBLE_DEVICES= .venv/bin/python -m ml.eval.selective_big [--med <npz outside the repo>] -> reports/v6/selective_big.json"""
import argparse, json, os
from pathlib import Path
import numpy as np, pandas as pd
R = Path(__file__).resolve().parents[2]; D = Path(os.environ.get("SKINNOVA_DATA", Path.home() / "skinnova-data")); TARGET = 0.82


def selective(Q, t, k, case, rng, target=TARGET):
    hit = (np.argsort(-Q, 1)[:, :k] == t[:, None]).any(1); conf = -np.sort(-Q, 1)[:, :k].sum(1); cov, acc = [], []
    for _ in range(20):
        f = rng.integers(0, 5, case.max() + 1)[case]; ans = np.zeros(len(t), bool)
        for j in range(5):
            tr = f != j; o = np.argsort(-conf[tr]); cum = np.cumsum(hit[tr][o]) / np.arange(1, tr.sum() + 1); ok = np.where((cum >= target) & (np.arange(tr.sum()) >= 29))[0]
            if len(ok): ans[~tr] = conf[~tr] >= conf[tr][o][ok[-1]]
        cov.append(ans.mean()); acc.append(hit[ans].mean() if ans.any() else np.nan)
    ids = [np.where(case == c)[0] for c in range(case.max() + 1)]; bs = [hit[np.concatenate([ids[c] for c in rng.integers(0, len(ids), len(ids))])].mean() for _ in range(1000)]
    return {"overall": float(hit.mean()), "overall_ci95": [float(np.percentile(bs, q)) for q in (2.5, 97.5)], "coverage_at_target": float(np.mean(cov)), "held_out_accuracy": float(np.nanmean(acc)) if np.isfinite(acc).any() else None, "coverage_range": [float(min(cov)), float(max(cov))]}


def main():
    a = argparse.ArgumentParser(); a.add_argument("--med", default=""); a = a.parse_args()
    cc = json.loads((R / "reports/v4/classes_v4b0.json").read_text()); C = cc["classes"]; d = pd.read_csv(D / "data/processed/v5/preds/v4b0/india_val.csv", low_memory=False).set_index("img"); y = np.array([C.index(v) for v in d.y]); case = pd.factorize(d.case_id)[0]
    n = lambda p: p / p.sum(1, keepdims=True); v1 = pd.read_csv(D / "data/splits/v4_run1/val.csv", usecols=["img", "cls"]); S = {"v4b0": n(d[[f"p_{c}" for c in C]].values)}
    from ml.eval.big_judge import fit_T, temper
    sm = lambda L: np.exp(L - L.max(1, keepdims=True)) / np.exp(L - L.max(1, keepdims=True)).sum(1, keepdims=True)
    for m in ("dinov2b", "monet"):
        z = np.load(D / f"kaggle_out/v4_{m}/teacher_logits_t_{m}.npz", allow_pickle=False); assert list(z["classes"]) == C and list(z["img_val"]) == list(v1.img)
        T = fit_T(sm(z["L_val"].astype(np.float64)), [C.index(c) for c in v1.cls]); ix = {p: i for i, p in enumerate(z["img_india_val"].tolist())}; S[m] = temper(sm(z["L_india_val"][[ix[p] for p in d.index]].astype(np.float64)), T)
    S["dinov2b+monet"] = (S["dinov2b"] + S["monet"]) / 2
    if a.med:
        z = np.load(a.med, allow_pickle=False); ix = {p: i for i, p in enumerate(z["img"].tolist())}; S["medsiglip"] = n(z["P"][[ix[p] for p in d.index]].astype(np.float64)); S["dinov2b+monet+medsiglip"] = (S["dinov2b"] + S["monet"] + S["medsiglip"]) / 3
    gs = sorted(set(cc["group"].values())); G = np.array([[cc["group"][c] == g for g in gs] for c in C], float); out = {"note": "validation, information only; india_val also chose epochs and models, so these figures are optimistic", "target": TARGET, "n": int(len(y)), "patients": int(case.max() + 1)}
    for s, P in S.items():
        for lev, Q, t, k in (("condition_top1", P, y, 1), ("family_top1", P @ G, G[y].argmax(1), 1), ("condition_top3", P, y, 3), ("family_top3", P @ G, G[y].argmax(1), 3)):
            r = out[f"{s}|{lev}"] = selective(Q, t, k, case, np.random.default_rng(3407)); print(f"{s:26s} {lev:15s} all {100*r['overall']:.1f} [{100*r['overall_ci95'][0]:.1f}, {100*r['overall_ci95'][1]:.1f}]  answered at 82 %: {100*r['coverage_at_target']:.0f} % of photos, correct {100*(r['held_out_accuracy'] or 0):.1f}")
    (R / "reports/v6/selective_big.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__": main()
