"""Equal-weight probability mean of the finished 35-class teachers on india_val (nothing tuned; temperature from `val`), against each teacher and the app model, with a patient bootstrap and the 82 % selective coverage.
CUDA_VISIBLE_DEVICES= .venv/bin/python -m ml.eval.teachers_ensemble -> reports/v6/teachers_v4_ensemble.json. Validation only."""
import hashlib, json
from pathlib import Path
import numpy as np, pandas as pd, torch
from ml.cv.compare_v4 import fit_T
from ml.eval.scorecard import ci
R = Path(__file__).resolve().parents[2]; OUT = Path.home() / "skinnova-data/kaggle_out"
def selective(hit, conf, case, target=0.82, reps=20):
    rng = np.random.default_rng(3407); C, A = [], []
    for _ in range(reps):
        f = rng.integers(0, 5, case.max() + 1)[case]; an = np.zeros(len(hit), bool)
        for j in range(5):
            tr = f != j; o = np.argsort(-conf[tr]); cu = np.cumsum(hit[tr][o]) / np.arange(1, tr.sum() + 1); ok = np.where((cu >= target) & (np.arange(tr.sum()) >= 29))[0]
            if len(ok): an[~tr] = conf[~tr] >= conf[tr][o][ok[-1]]
        C.append(an.mean()); A.append(hit[an].mean() if an.any() else np.nan)
    return {"coverage": float(np.mean(C)), "held_out_accuracy": float(np.nanmean(A))}
def main():
    c = json.loads((R / "data/splits/v4_run1/classes.json").read_text()); cl = c["classes"]; gs = sorted(set(c["group"].values())); G = np.array([[c["group"][x] == g for g in gs] for x in cl], float)
    iv = pd.read_csv(R / "data/splits/v4_run1/india_val.csv", low_memory=False); va = pd.read_csv(R / "data/splits/v4_run1/val.csv", low_memory=False); y = np.array([cl.index(x) for x in iv.cls]); yv = [cl.index(x) for x in va.cls]; P, sha = {}, {}
    for n in ("dinov2b", "monet"):
        p = OUT / f"v4_{n}/teacher_logits_t_{n}.npz"; z = np.load(p, allow_pickle=False); sha[n] = hashlib.sha256(p.read_bytes()).hexdigest(); assert list(z["classes"]) == cl and list(z["img_india_val"]) == list(iv.img) and list(z["img_val"]) == list(va.img)
        T = fit_T(torch.tensor(z["L_val"].astype(np.float32)), yv); P[n] = (torch.tensor(z["L_india_val"].astype(np.float32)) / T).softmax(1).numpy().astype(float)
    b = pd.read_csv(R / "data/processed/v5/preds/v4b0/india_val.csv", low_memory=False).set_index("img").loc[iv.img]; case = pd.factorize(b.case_id)[0]; P["v4b0"] = b[[f"p_{x}" for x in cl]].values; P["both"] = (P["dinov2b"] + P["monet"]) / 2
    h = lambda q, k: (np.argsort(-q, 1)[:, :k] == y[:, None]).any(1).astype(float); f = lambda q: ((q @ G).argmax(1) == G[y].argmax(1)).astype(float); out = {"n": len(y), "patients": int(case.max() + 1), "npz_sha256": sha}
    for n, q in P.items(): out[n] = {"top1": float(h(q, 1).mean()), "top3": float(h(q, 3).mean()), "family": float(f(q).mean()), "nll": float(-np.log(np.clip(q[range(len(y)), y], 1e-7, 1)).mean()), "selective82": {f"top{k}": selective(h(q, k), -np.sort(-q, 1)[:, :k].sum(1), case) for k in (1, 3)}}
    for o in ("dinov2b", "v4b0"): out[f"both_minus_{o}"] = {f"top{k}": ci(h(P["both"], k) - h(P[o], k), case) for k in (1, 3)} | {"family": ci(f(P["both"]) - f(P[o]), case)}
    tone = b.tone.astype(str).values; light, dark = tone == "fitz_3", np.isin(tone, ["fitz_5_6"]); out["tone_counts"] = pd.Series(tone).value_counts().to_dict(); assert light.sum() >= 30 and dark.sum() >= 30, out["tone_counts"]
    gap = lambda q: h(q, 3)[light].mean() - h(q, 3)[dark].mean(); rng = np.random.default_rng(3407); ids = [np.where(case == k)[0] for k in range(case.max() + 1)]
    def gap_ci(q):
        x = h(q, 3); v = []
        for _ in range(2000):
            j = np.concatenate([ids[k] for k in rng.integers(0, len(ids), len(ids))]); v.append(x[j][light[j]].mean() - x[j][dark[j]].mean())
        return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
    out["tone_gap_top3_light_minus_dark"] = {n: {"gap": float(gap(q)), "ci95": gap_ci(q), "light": float(h(q, 3)[light].mean()), "dark": float(h(q, 3)[dark].mean())} for n, q in P.items()}
    for n, g in out["tone_gap_top3_light_minus_dark"].items(): print(n, {k: (round(100 * v, 1) if not isinstance(v, list) else [round(100 * x, 1) for x in v]) for k, v in g.items()})
    (R / "reports/v6/teachers_v4_ensemble.json").write_text(json.dumps(out, indent=1)); print({k: v for k, v in out.items() if k in ("both", "both_minus_v4b0")})
if __name__ == "__main__": main()
