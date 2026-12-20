"""V8-BLEND (docs/rules.md): SkinNova Compact (v4b0, 4 views) mixed into the DINOv2 pair, q = (1 - w) * pair + w * v4b0.
w is chosen on india_val only; the candidate is judged against the pair on the validation sets, and india_test is read once,
only when the validation items pass.

  .venv/bin/python -m ml.eval.v8_blend            # validation sets -> reports/v8/v8_blend.json
  .venv/bin/python -m ml.eval.v8_blend --test-once  # adds india_test (refuses if it was read for this rule already)
"""
from __future__ import annotations

import argparse
import json
import sys

import numpy as np

from ml.eval.big_judge import D, R, SETS, blend, load_model, temper

GRID = (0.1, 0.2, 0.3, 0.4, 0.5)
REPORT = R / "reports/v8/v8_blend.json"
NAMES = {"dinov2b": "big_dinov2b_int8.tflite", "dinov2b48": "big_dinov2b48_int8.tflite"}


def mix(pair: np.ndarray, compact: np.ndarray, w: float) -> np.ndarray:
    """The app's mix (BigMath.mix): rows of both must sum to 1; so does the result."""
    if pair.shape != compact.shape: raise ValueError("pair and compact answer for different photos or classes")
    return (1.0 - w) * pair + w * compact


def choose(top3: dict[float, float]) -> float:
    """Best india_val top 3; ties go to the smaller weight."""
    best = max(top3.values())
    return min(w for w, v in top3.items() if v >= best - 1e-12)


def main(argv=None):
    a = argparse.ArgumentParser(); a.add_argument("--test-once", action="store_true"); a = a.parse_args(argv)
    import pandas as pd
    from ml.common.paths import report_meta
    from ml.cv.ladder_v5 import lesion
    from ml.eval import scorecard as sc
    lad = json.loads((R / "reports/v8/v8pair_ladder.json").read_text()); ms = lad["members"]; T = lad["temperature"]
    cc = json.loads((R / "reports/v4/classes_v4b0.json").read_text()); C = cc["classes"]; pc = [f"p_{c}" for c in C]
    pair_cfg = json.loads((R / "android/app/src/main/assets/cv/pair.json").read_text())
    if pair_cfg["classes"] != C: raise ValueError("the app's pair classes are not v4b0's classes")
    raw = {}
    for m in ms:
        sets, h = load_model(m)
        if h != lad["files_sha256"][m]: raise ValueError(f"{m}: cached predictions come from another file")
        raw[m] = {s: (i, temper(p, T[m])) for s, (i, p) in sets.items()}
    champ = {s: pd.read_csv(D / f"data/processed/v5/preds/v4b0/{s}.csv", low_memory=False).drop_duplicates("img").set_index("img") for s in SETS}
    h3 = lambda L: (L["top"] == L["y"][:, None]).any(1)

    def loaded(s, P):
        im = raw[ms[0]][s][0]; o = champ[s].loc[im].reset_index(); n = o[["img", "case_id", "y", "tone", "source"]].copy(); n[pc] = P
        return o, sc.load(n, cc)

    pair = {s: blend([raw[m][s] for m in ms])[1] for s in SETS}
    comp = {s: champ[s].loc[raw[ms[0]][s][0]][pc].to_numpy(np.float64) for s in SETS}
    Lp = {s: loaded(s, pair[s])[1] for s in SETS}
    grid = {}
    for w in GRID:
        grid[w] = {s: float(h3(loaded(s, mix(pair[s], comp[s], w))[1]).mean()) for s in SETS}
    w = choose({k: v["india_val"] for k, v in grid.items()})
    Lb = {s: loaded(s, mix(pair[s], comp[s], w))[1] for s in SETS}
    top3 = {s: {"pair": float(h3(Lp[s]).mean()), "blend": float(h3(Lb[s]).mean())} for s in SETS}
    gain = sc.paired(Lp["india_val"], Lb["india_val"], h3(Lp["india_val"]), h3(Lb["india_val"]))
    item1 = bool(gain["gain"] >= 0.01 - 1e-12 and gain["ci95"][0] > 0)
    item2 = bool(all(top3[s]["blend"] >= top3[s]["pair"] - 0.005 - 1e-12 for s in ("val", "fitz_val", "isic_val")))
    # V5-lesion with the pair as the champion
    L = {}
    o, _ = loaded("isic_val", pair["isic_val"])
    L["isic_val"] = {"champion": lesion(o, pair["isic_val"], C, o.case_id.values), "challenger": lesion(o, mix(pair["isic_val"], comp["isic_val"], w), C, o.case_id.values)}
    for t in ("fitz_1_2", "fitz_3_4", "fitz_5_6", "unknown"):
        k = (Lp["val"]["d"].tone == t).values
        L[f"val_{t}"] = {x: lesion(v["d"][k], v["P"][k], C, v["d"].case_id.values[k]) for x, v in (("champion", Lp["val"]), ("challenger", Lb["val"]))}
    fine = lambda v, need: v["champion"] is None or min(v["champion"]["n_malignant"], v["champion"]["n_benign"]) < need or v["challenger"]["auroc"] >= v["champion"]["auroc"] - 1e-9
    item3 = bool(fine(L["isic_val"], 10) and all(fine(v, 50) for x, v in L.items() if x != "isic_val"))
    old = json.loads(REPORT.read_text()) if REPORT.exists() else {}
    out = {"rule": "V8-BLEND", **report_meta(model_sha=",".join(f"{m}:{lad['files_sha256'][m]}" for m in ms) + ",v4b0:scorecard CSVs"),
           "grid_top3": {str(k): v for k, v in grid.items()}, "w": w, "top3": top3, "india_val_gain": gain,
           "item1_india_val_gain": item1, "item2_no_drop": item2, "item3_lesion": item3, "lesion_auroc": L}
    if old.get("test"): out["test"] = old["test"]
    if a.test_once:
        if old.get("test"): sys.exit("india_test was read for V8-BLEND already; nothing is run again")
        if old and old.get("w") != w: sys.exit("the chosen weight changed since the validation run; refusing")
        if not (item1 and item2 and item3):
            out["test"] = {"run": False, "why": "validation items failed, so the candidate is not adopted and india_test is not read"}
        else:
            from ml.eval.final_exam import CACHE, split_imgs
            imgs = split_imgs(); Pm = []
            for m in ms:
                z = np.load(CACHE / f"{m}.npz", allow_pickle=False)
                if str(z["sha256"]) != lad["files_sha256"][m] or [str(x) for x in z["img"]] != imgs: raise ValueError(f"{m}: india_test cache is not this file / split")
                Pm.append((imgs, temper(z["P"].astype(np.float64), T[m])))
            tp = blend(Pm)[1]; ch = pd.read_csv(D / "data/processed/v5/preds/v4b0/india_test.csv", low_memory=False)
            if ch.img.astype(str).tolist() != imgs: raise ValueError("v4b0's india_test CSV is not in split order")
            def lt(P):
                n = ch[["img", "case_id", "y", "tone", "source"]].copy(); n[pc] = P; return sc.load(n, cc)
            Ltp, Ltb = lt(tp), lt(mix(tp, ch[pc].to_numpy(np.float64), w))
            out["test"] = {"run": True, "n": int(len(ch)), "pair_top3": sc.score(Ltp)["leaf_top3"], "blend_top3": sc.score(Ltb)["leaf_top3"],
                           "pair_top1": sc.score(Ltp)["leaf_top1"]["value"], "blend_top1": sc.score(Ltb)["leaf_top1"]["value"],
                           "gain_top3": sc.paired(Ltp, Ltb, h3(Ltp), h3(Ltb))}
            out["test"]["item4_not_below_pair"] = bool(out["test"]["blend_top3"]["value"] >= out["test"]["pair_top3"]["value"] - 1e-12)
    t = out.get("test", {})
    out["adopted"] = bool(item1 and item2 and item3 and t.get("item4_not_below_pair") is True)
    REPORT.parent.mkdir(parents=True, exist_ok=True); REPORT.write_text(json.dumps(out, indent=1))
    print(json.dumps({k: out[k] for k in ("w", "top3", "india_val_gain", "item1_india_val_gain", "item2_no_drop", "item3_lesion", "adopted")}, indent=1))
    if t: print("test", json.dumps(t)[:600])


if __name__ == "__main__":
    main()
