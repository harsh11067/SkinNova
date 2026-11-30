"""V6-MED: linear head on frozen MedSigLIP features, judged by the written rule.  CUDA_VISIBLE_DEVICES= .venv/bin/python -m ml.cv.med_head --dir ~/skinnova-data/kaggle_out/v6_med -> reports/v6/med_head.json (numbers only; features and head stay outside the repo).
Settings (L2 strength, temperature) come from `val` without SCIN and PAD-UFES-20, which MedSigLIP saw in pre-training. india_val is only read at the end."""
import argparse, hashlib, json
from pathlib import Path
import numpy as np, pandas as pd, torch
R = Path(__file__).resolve().parents[2]; SEEN = {"scin", "pad_ufes20"}; GRID = (1e-5, 3e-5, 1e-4, 3e-4, 1e-3, 3e-3)


def load_parts(d, view):
    """{split: (imgs, F)} from the per-GPU parts; duplicate photos or non-finite rows are an error."""
    out, sha = {}, {}
    for f in sorted(Path(d).glob(f"med_{view}_*.npz")):
        z = np.load(f, allow_pickle=False); sha[f.name] = hashlib.sha256(f.read_bytes()).hexdigest(); F = z["F"]; assert len(F) == len(z["img"]) == len(z["split"]) and np.isfinite(F).all(), f
        for s in np.unique(z["split"]): m = z["split"] == s; out.setdefault(str(s), []).append((z["img"][m], F[m]))
    res = {}
    for s, v in out.items():
        im = np.concatenate([a for a, _ in v]); assert len(set(im.tolist())) == len(im), f"{s}: a photo occurs twice"; res[s] = (im.tolist(), np.concatenate([b for _, b in v]))
    return res, sha


def rows(df, part):
    """Feature rows in the order of df; photos without features are dropped and counted, never filled in."""
    ix = {p: i for i, p in enumerate(part[0])}; keep = np.array([p in ix for p in df.img]); return keep, part[1][[ix[p] for p in df.img[keep]]].astype(np.float32)


def fit(X, y, w, n, l2, steps=60, seed=3407):
    """Multinomial logistic regression, full batch L-BFGS; L2 on the weights only."""
    torch.manual_seed(seed); W = torch.zeros(X.shape[1], n, requires_grad=True); b = torch.zeros(n, requires_grad=True); opt = torch.optim.LBFGS([W, b], lr=1, max_iter=steps, history_size=10, line_search_fn="strong_wolfe"); ws = w / w.sum()
    def step(): opt.zero_grad(); l = (torch.nn.functional.cross_entropy(X @ W + b, y, reduction="none") * ws).sum() + l2 * (W ** 2).sum(); l.backward(); return l
    opt.step(step); return W.detach(), b.detach()


def main():
    from ml.cv.compare_v4 import fit_T
    from ml.eval.scorecard import ci
    a = argparse.ArgumentParser(); a.add_argument("--dir", required=True); a.add_argument("--save", default=""); a.add_argument("--report", default=str(R / "reports/v6/med_head.json")); a = a.parse_args(); torch.set_num_threads(3); cj = json.loads((R / "data/splits/v4/classes.json").read_text()); cl = cj["classes"]; cc = json.loads((R / "reports/v4/classes_v4b0.json").read_text()); C = cc["classes"]
    open("/proc/self/oom_score_adj", "w").write("1000")      # dies first if memory runs short, never the training
    P, sha = load_parts(Path(a.dir).expanduser(), "id"); shah = {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in sorted(Path(a.dir).expanduser().glob("med_h_*.npz"))}; get = lambda s: pd.read_csv(R / f"data/splits/v4/{s}.csv", low_memory=False); tr, va, iv = get("train"), get("val"), get("india_val")
    k, Xt = rows(tr, P["train"]); tr = tr[k].reset_index(drop=True); kv, Xv = rows(va, P["val"]); ki, Xi = rows(iv, P["india_val"]); assert kv.all() and ki.all(), "evaluation photos without features"
    mu, sd = Xt.mean(0), Xt.std(0) + 1e-6; z = lambda X: torch.from_numpy((X - mu) / sd); del P; Xt -= mu; Xt /= sd; Xt, Xv, Xi = torch.from_numpy(Xt), z(Xv), z(Xi); y = torch.tensor([cl.index(c) for c in tr.cls]); n = tr.cls.map(tr.cls.value_counts()).values; w = torch.tensor(1 / np.sqrt(n), dtype=torch.float32)
    ok = ~va.source.isin(SEEN).values; yv = torch.tensor([cl.index(c) for c in va.cls]); T = lambda L: fit_T(L[ok], yv[ok]); grid = {}
    for l2 in GRID: W, b = fit(Xt, y, w, len(cl), l2); L = Xv @ W + b; t = T(L); grid[l2] = float(torch.nn.functional.cross_entropy(L[ok] / t, yv[ok])); print(l2, round(grid[l2], 4), flush=True)
    l2 = min(grid, key=grid.get); W, b = fit(Xt, y, w, len(cl), l2, steps=150); t = T(Xv @ W + b); q = ((Xi @ W + b) / t).softmax(1).numpy().astype(float); M = np.zeros((len(cl), len(C)))
    for i, c in enumerate(cl): M[i, C.index(cj["to_champion"][c] if cj["to_champion"][c] in C else "other_skin")] = 1
    q = q @ M
    if a.save: assert R not in Path(a.save).resolve().parents, "MedSigLIP outputs stay outside the repository (V6-MED)"; np.savez(a.save, img=np.array(iv.img.tolist(), dtype=str), P=q.astype(np.float32))
    d = pd.read_csv(R / "data/processed/v5/preds/v4b0/india_val.csv", low_memory=False).set_index("img").loc[iv.img]; Y = np.array([C.index(c) for c in d.y]); case = pd.factorize(d.case_id)[0]; gs = sorted(set(cc["group"].values())); G = np.array([[cc["group"][x] == g for g in gs] for x in C], float); S = {"medsiglip": q, "v4b0": d[[f"p_{c}" for c in C]].values}
    v1 = pd.read_csv(R / "data/splits/v4_run1/val.csv", low_memory=False)
    for nme in ("dinov2b", "monet"):
        zz = np.load(Path.home() / f"skinnova-data/kaggle_out/v4_{nme}/teacher_logits_t_{nme}.npz", allow_pickle=False); tt = fit_T(torch.tensor(zz["L_val"].astype(np.float32)), [C.index(c) for c in v1.cls]); ix = {p: i for i, p in enumerate(zz["img_india_val"].tolist())}; S[nme] = (torch.tensor(zz["L_india_val"][[ix[p] for p in iv.img]].astype(np.float32)) / tt).softmax(1).numpy().astype(float)
    S["two"] = (S["dinov2b"] + S["monet"]) / 2; S["three"] = (S["dinov2b"] + S["monet"] + S["medsiglip"]) / 3; h = lambda p, k: (np.argsort(-p, 1)[:, :k] == Y[:, None]).any(1).astype(float); f = lambda p: ((p @ G).argmax(1) == G[Y].argmax(1)).astype(float)
    out = {"features": sha | shah, "n_train_with_features": len(tr), "n_train": int(len(k)), "views": "id", "l2": l2, "grid_val_nll_without_scin_pad": {str(x): v for x, v in grid.items()}, "temperature": t, "n_val_used_for_settings": int(ok.sum()), "india_val": {x: {"top1": float(h(p, 1).mean()), "top3": float(h(p, 3).mean()), "family": float(f(p).mean())} for x, p in S.items()}}
    out["three_minus_two"] = {"top3": ci(h(S["three"], 3) - h(S["two"], 3), case), "top1": ci(h(S["three"], 1) - h(S["two"], 1), case)}; out["V6_MED_third_teacher"] = bool(out["three_minus_two"]["top3"]["value"] >= 0.01 - 1e-9); Path(a.report).write_text(json.dumps(out, indent=1)); print(json.dumps(out["india_val"], indent=0), out["three_minus_two"], "third teacher:", out["V6_MED_third_teacher"])


if __name__ == "__main__":
    main()
