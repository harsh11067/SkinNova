"""V6-BIG, information only: ladder items that can be computed from the teachers' saved two-view logits (val, india_val). No isic_val / fitz_val logits exist, so this can fail a candidate early but never pass one.
CUDA_VISIBLE_DEVICES= .venv/bin/python -m ml.eval.big_partial -> reports/v6/big_partial.json"""
import json
from pathlib import Path
import numpy as np, pandas as pd, torch
from ml.cv.compare_v4 import fit_T
from ml.cv.ladder_v5 import lesion
from ml.eval import scorecard as sc
R = Path(__file__).resolve().parents[2]; P = R / "data/processed/v5/preds/v4b0"
def main():
    cc = json.loads((R / "reports/v4/classes_v4b0.json").read_text()); C = cc["classes"]; pr = {}
    for n in ("dinov2b", "monet"):
        z = np.load(Path.home() / f"skinnova-data/kaggle_out/v4_{n}/teacher_logits_t_{n}.npz", allow_pickle=False); assert list(z["classes"]) == C
        va = pd.read_csv(R / "data/splits/v4_run1/val.csv", low_memory=False); assert list(va.img) == list(z["img_val"]); T = fit_T(torch.tensor(z["L_val"].astype(np.float32)), [C.index(x) for x in va.cls])
        pr[n] = {s: pd.DataFrame((torch.tensor(z[f"L_{s}"].astype(np.float32)) / T).softmax(1).numpy().astype(float), index=z[f"img_{s}"].tolist(), columns=[f"p_{c}" for c in C]) for s in ("val", "india_val")}
    pr["both"] = {s: (pr["dinov2b"][s] + pr["monet"][s]) / 2 for s in ("val", "india_val")}; out = {"note": "information only: two views, val and india_val; items 4 (fitz), 5 and isic lesion are not measured"}
    for n, q in pr.items():
        old, new = {}, {}
        for s in ("india_val", "val"):
            d = pd.read_csv(P / f"{s}.csv", low_memory=False).drop_duplicates("img"); o = d[d.img.isin(q[s].index)].reset_index(drop=True); x = o[["img", "case_id", "y", "tone", "source"]].copy(); x[[f"p_{c}" for c in C]] = q[s].loc[o.img.values].values; old[s], new[s] = sc.load(o, cc), sc.load(x, cc)
            if s == "val": m = (o.source == "scin").values; old["scin_val"], new["scin_val"] = sc.load(o[m].reset_index(drop=True), cc), sc.load(x[m].reset_index(drop=True), cc)
        r = sc.ladder(old, new, fixtures_under_triage=0); ov, nv = old["val"], new["val"]; m = (ov["d"].tone == "unknown").values; L = {k: lesion(v["d"][m], v["P"][m], C, v["d"].case_id.values[m]) for k, v in (("champion", ov), ("challenger", nv))}; i = C.index("suspicious_lesion"); y = ov["y"] == i
        out[n] = {k: r[k] for k in ("items", "india_val_top3", "india_val_group", "suspicious_recall_p15", "suspicious_newly_missed", "tone_gap_top3", "continuity_top3")} | {"lesion_val_unknown": L, "newly_caught": int(((ov["P"][y, i] < .15) & (nv["P"][y, i] >= .15)).sum()), "flagged_nonsuspicious_val": [float((ov["P"][~y, i] >= .15).mean()), float((nv["P"][~y, i] >= .15).mean())]}
    (R / "reports/v6/big_partial.json").write_text(json.dumps(out, indent=1))
    for n in pr:
        v = out[n]; print(n, v["items"], "top3", round(100 * v["india_val_top3"]["gain"], 1), "tone", [round(100 * x, 2) for x in v["tone_gap_top3"]["india_val"]], "recall", [round(100 * x, 1) for x in v["suspicious_recall_p15"]], "missed", v["suspicious_newly_missed"], "caught", v["newly_caught"], "flag non-susp", [round(100 * x, 1) for x in v["flagged_nonsuspicious_val"]], "lesion", [round(v["lesion_val_unknown"][k]["auroc"], 4) for k in ("champion", "challenger")], "cont", {k: round(100 * x, 1) for k, x in v["continuity_top3"].items()})
if __name__ == "__main__": main()
