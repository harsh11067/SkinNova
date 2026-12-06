"""V7-SSL verdict from saved outputs: `_t7_ssl` (DINOv2-B after self-supervised pre-training, fine-tuned with the exact `_t5_dinov2b` recipe) against `_t5_dinov2b`.
  .venv/bin/python -m ml.eval.ssl_judge --cand models/cv/teacher_logits_t7_ssl.npz  -> reports/v7/ssl_judge.json
India top 3 in the 35 champion classes (48 summed, as teacher_cv1); replaces iff >= 0.79817 + 1.0 pt. Paired patient-bootstrap CI; lesion AUROC (ladder_v5.lesion) on val, fitz_val, isic_val beside it."""
import argparse, hashlib, json
from pathlib import Path
import numpy as np, pandas as pd, torch
from ml.cv.compare_v4 import fit_T
from ml.cv.ladder_v5 import lesion
from ml.eval.scorecard import ci
R = Path(__file__).resolve().parents[2]; BASE_TOP3, BAR = 0.79817, 0.010
def main():
    a = argparse.ArgumentParser(); a.add_argument("--cand", required=True); a.add_argument("--base", default=str(R / "models/cv/teacher_logits_t5_dinov2b.npz"))
    a.add_argument("--base-fitz", default=str(R / "models/cv/teacher_logits_t5_dinov2b_fitz.npz")); a.add_argument("--report", default=str(R / "reports/v7/ssl_judge.json")); a = a.parse_args()
    cj = json.loads((R / "data/splits/v4/classes.json").read_text()); cl = cj["classes"]; cc = json.loads((R / "reports/v4/classes_v4b0.json").read_text()); C = cc["classes"]
    K = np.zeros((len(cl), len(C)))
    for i, x in enumerate(cl): t = cj["to_champion"][x]; K[i, C.index(t if t in C else "other_skin")] = 1
    D = {s: pd.read_csv(R / f"data/splits/v4/{s}.csv", low_memory=False) for s in ("val", "india_val", "isic_val", "fitz_val")}
    def probs(files):
        Z = {}; sha = {}
        for f in files:
            z = np.load(f, allow_pickle=False); sha[Path(f).name] = hashlib.sha256(Path(f).read_bytes()).hexdigest(); assert list(z["classes"]) == cl, f
            for s in D:
                if f"L_{s}" in z.files: ix = {p: i for i, p in enumerate(z[f"img_{s}"].tolist())}; Z[s] = torch.tensor(z[f"L_{s}"][[ix[p] for p in D[s].img]].astype(np.float32))
        assert set(Z) == set(D), set(D) - set(Z); T = fit_T(Z["val"], [cl.index(x) for x in D["val"].cls]); return {s: (l / T).softmax(1).numpy().astype(float) for s, l in Z.items()}, T, sha
    P = {}; meta = {}
    for n, fs in (("t7_ssl", [Path(a.cand).expanduser()]), ("t5_dinov2b", [a.base, a.base_fitz])): P[n], T, sha = probs(fs); meta[n] = {"temperature": T, "sha256": sha}
    b = pd.read_csv(R / "data/processed/v5/preds/v4b0/india_val.csv", low_memory=False).drop_duplicates("img").set_index("img").loc[D["india_val"].img]; y = np.array([C.index(x) for x in b.y]); case = pd.factorize(b.case_id)[0]
    h = lambda q, k: (np.argsort(-q @ K, 1)[:, :k] == y[:, None]).any(1).astype(float)
    out = {"rule": "V7-SSL", "files": meta, "india_val": {n: {"top1": float(h(p["india_val"], 1).mean()), "top3": float(h(p["india_val"], 3).mean())} for n, p in P.items()}}
    out["t7_minus_t5_top3"] = ci(h(P["t7_ssl"]["india_val"], 3) - h(P["t5_dinov2b"]["india_val"], 3), case); out["t7_minus_t5_top1"] = ci(h(P["t7_ssl"]["india_val"], 1) - h(P["t5_dinov2b"]["india_val"], 1), case)
    out["lesion_auroc"] = {s: {n: lesion(D[s].assign(y=D[s].cls), P[n][s], cl, D[s].group_id.values) for n in P} for s in ("val", "fitz_val", "isic_val")}
    out["bar_top3"] = BASE_TOP3 + BAR; out["V7_SSL_replaces_t5"] = bool(out["india_val"]["t7_ssl"]["top3"] >= BASE_TOP3 + BAR - 1e-9)
    Path(a.report).parent.mkdir(exist_ok=True); Path(a.report).write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k not in ("files",)}, indent=1)[:3000])
if __name__ == "__main__": main()
