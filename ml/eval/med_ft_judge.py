"""V7-MED-FT verdict from saved outputs (no GPU): fine-tuned MedSigLIP against / with the 48-class teachers, India top 3 in the 35 champion classes.
  .venv/bin/python -m ml.eval.med_ft_judge --npz ~/skinnova-data/kaggle_out/v7/teacher_logits_t7_med_judge.npz  -> reports/v7/med_ft_judge.json (numbers only; MedSigLIP outputs stay outside the repo, V6-MED)."""
import argparse, hashlib, json
from pathlib import Path
import numpy as np, pandas as pd, torch
from ml.cv.compare_v4 import fit_T
from ml.eval.scorecard import ci
R = Path(__file__).resolve().parents[2]; SEEN = {"scin", "pad_ufes20"}; BAR_ALONE, BAR_ADD = 0.79817, 0.010
TEACH = {"dinov2b48": R / "models/cv/teacher_logits_t5_dinov2b.npz", "monet48": Path.home() / "skinnova-data/kaggle_out/v5_monet/teacher_logits_t5_monet.npz",
         "dinov2b35": Path.home() / "skinnova-data/kaggle_out/v4_dinov2b/teacher_logits_t_dinov2b.npz", "monet35": Path.home() / "skinnova-data/kaggle_out/v4_monet/teacher_logits_t_monet.npz"}
def main():
    a = argparse.ArgumentParser(); a.add_argument("--npz", required=True); a.add_argument("--report", default=str(R / "reports/v7/med_ft_judge.json")); a = a.parse_args()
    cc = json.loads((R / "reports/v4/classes_v4b0.json").read_text()); C = cc["classes"]; iv = pd.read_csv(R / "data/splits/v4/india_val.csv", low_memory=False)
    b = pd.read_csv(R / "data/processed/v5/preds/v4b0/india_val.csv", low_memory=False).drop_duplicates("img").set_index("img").loc[iv.img]; y = np.array([C.index(x) for x in b.y]); case = pd.factorize(b.case_id)[0]
    P, sha = {"v4b0": b[[f"p_{x}" for x in C]].values}, {}
    for n, f in {"medsiglip": Path(a.npz).expanduser(), **TEACH}.items():
        z = np.load(f, allow_pickle=False); sha[n] = hashlib.sha256(f.read_bytes()).hexdigest(); cl = list(z["classes"])
        cj = cc if cl == C else json.loads((R / "data/splits/v4/classes.json").read_text()); assert cj["classes"] == cl, n
        va = pd.read_csv(R / ("data/splits/v4_run1" if cl == C else "data/splits/v4") / "val.csv", low_memory=False); assert list(z["img_val"]) == list(va.img), n
        ok = ~va.source.isin(SEEN).values if n == "medsiglip" else np.ones(len(va), bool); Lv = torch.tensor(z["L_val"].astype(np.float32)); assert torch.isfinite(Lv).all(), n
        T = fit_T(Lv[ok], [cl.index(x) for x in va.cls[ok]]); ix = {p: i for i, p in enumerate(z["img_india_val"].tolist())}; Li = torch.tensor(z["L_india_val"][[ix[p] for p in iv.img]].astype(np.float32))
        K = np.zeros((len(cl), len(C)))
        for i, x in enumerate(cl): t = x if cl == C else cj["to_champion"][x]; K[i, C.index(t if t in C else "other_skin")] = 1
        P[n] = (Li / T).softmax(1).numpy().astype(float) @ K; sha[n + "_T"] = T
    P["two48"] = (P["dinov2b48"] + P["monet48"]) / 2; P["three48"] = (P["dinov2b48"] + P["monet48"] + P["medsiglip"]) / 3
    P["two35"] = (P["dinov2b35"] + P["monet35"]) / 2; P["three35"] = (P["dinov2b35"] + P["monet35"] + P["medsiglip"]) / 3
    h = lambda q, k: (np.argsort(-q, 1)[:, :k] == y[:, None]).any(1).astype(float)
    out = {"rule": "V7-MED-FT", "n": len(y), "patients": int(case.max() + 1), "npz_sha256_and_T": sha, "india_val": {n: {"top1": float(h(q, 1).mean()), "top3": float(h(q, 3).mean())} for n, q in P.items()}}
    out["medsiglip_minus_dinov2b48_top3"] = ci(h(P["medsiglip"], 3) - h(P["dinov2b48"], 3), case); out["three48_minus_two48_top3"] = ci(h(P["three48"], 3) - h(P["two48"], 3), case)
    out["information_three35_minus_two35_top3"] = ci(h(P["three35"], 3) - h(P["two35"], 3), case)
    alone, add = out["india_val"]["medsiglip"]["top3"], out["three48_minus_two48_top3"]["value"]
    out["joins_alone"] = bool(alone >= BAR_ALONE - 1e-9); out["joins_added"] = bool(add >= BAR_ADD - 1e-9); out["V7_MED_FT_joins_teachers"] = out["joins_alone"] or out["joins_added"]
    Path(a.report).parent.mkdir(exist_ok=True); Path(a.report).write_text(json.dumps(out, indent=1)); print(json.dumps({k: v for k, v in out.items() if k != "npz_sha256_and_T"}, indent=1))
if __name__ == "__main__": main()
