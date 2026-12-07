"""V7-FINAL selection (validation only): every equal-weight subset of the finished photo models on india_val, in the 35 champion classes.
  CUDA_VISIBLE_DEVICES= .venv/bin/python -m ml.eval.final_select [--dino48 <npz>]  -> reports/v7/final_select.json"""
import argparse, itertools, json
from pathlib import Path
import numpy as np, pandas as pd, torch
from ml.cv.compare_v4 import fit_T
R = Path(__file__).resolve().parents[2]; K = Path.home() / "skinnova-data/kaggle_out"; SEEN = {"scin", "pad_ufes20"}; TIE = 0.003
def members(d48):
    return {"dinov2b35": K / "v4_dinov2b/teacher_logits_t_dinov2b.npz", "monet35": K / "v4_monet/teacher_logits_t_monet.npz", "dinov2b48": Path(d48),
            "monet48": K / "v5_monet/teacher_logits_t5_monet.npz", "medsiglip": K / "v7/teacher_logits_t7_med_judge.npz"}
def probs(f, med, C, cc, iv):
    z = np.load(f, allow_pickle=False); cl = list(z["classes"]); cj = cc if cl == C else json.loads((R / "data/splits/v4/classes.json").read_text()); assert cj["classes"] == cl, f
    va = pd.read_csv(R / ("data/splits/v4_run1" if cl == C else "data/splits/v4") / "val.csv", low_memory=False); assert list(z["img_val"]) == list(va.img), f
    ok = ~va.source.isin(SEEN).values if med else np.ones(len(va), bool); T = fit_T(torch.tensor(z["L_val"].astype(np.float32))[ok], [cl.index(x) for x in va.cls[ok]])
    ix = {p: i for i, p in enumerate(z["img_india_val"].tolist())}; Li = torch.tensor(z["L_india_val"][[ix[p] for p in iv.img]].astype(np.float32)); M = np.zeros((len(cl), len(C)))
    for i, x in enumerate(cl): t = x if cl == C else cj["to_champion"][x]; M[i, C.index(t if t in C else "other_skin")] = 1
    return (Li / T).softmax(1).numpy().astype(float) @ M, T
def main():
    a = argparse.ArgumentParser(); a.add_argument("--dino48", default=str(R / "models/cv/teacher_logits_t5_dinov2b.npz")); a.add_argument("--report", default=str(R / "reports/v7/final_select.json")); a = a.parse_args()
    cc = json.loads((R / "reports/v4/classes_v4b0.json").read_text()); C = cc["classes"]; iv = pd.read_csv(R / "data/splits/v4/india_val.csv", low_memory=False)
    b = pd.read_csv(R / "data/processed/v5/preds/v4b0/india_val.csv", low_memory=False).drop_duplicates("img").set_index("img").loc[iv.img]; y = np.array([C.index(x) for x in b.y])
    gs = sorted(set(cc["group"].values())); G = np.array([[cc["group"][x] == g for g in gs] for x in C], float)
    P, T = {}, {}
    for n, f in members(a.dino48).items(): P[n], T[n] = probs(f, n == "medsiglip", C, cc, iv)
    m = lambda q: {"top1": float((q.argmax(1) == y).mean()), "top3": float((np.argsort(-q, 1)[:, :3] == y[:, None]).any(1).mean()), "family": float(((q @ G).argmax(1) == G[y].argmax(1)).mean())}
    rows = []
    for k in range(1, 6):
        for s in itertools.combinations(P, k): rows.append({"members": list(s), "n": k, "medsiglip": "medsiglip" in s, **m(sum(P[x] for x in s) / k)})
    pool = [r for r in rows if r["n"] >= 2]; best = max(r["top3"] for r in pool)
    pick = sorted([r for r in pool if r["top3"] >= best - TIE - 1e-12], key=lambda r: (r["n"], r["medsiglip"], -r["top3"]))[0]
    out = {"rule": "V7-FINAL selection", "dino48_file": a.dino48, "temperatures": T, "v4b0": m(b[[f"p_{x}" for x in C]].values), "best_top3": best, "pick": pick, "all": sorted(rows, key=lambda r: -r["top3"])}
    Path(a.report).write_text(json.dumps(out, indent=1)); print("v4b0", out["v4b0"]); [print(f'{r["top3"]:.4f} {r["top1"]:.4f} {r["family"]:.4f}  {"+".join(r["members"])}') for r in out["all"][:12]]; print("PICK", pick)
if __name__ == "__main__": main()
