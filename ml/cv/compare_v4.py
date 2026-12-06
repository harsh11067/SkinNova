"""CV-cmp / CV1 / CV2 (docs/decisions.md): v4 checkpoint vs the shipped v2 on the same val images, old 10-class mapping. Val only: no test set is opened.
  python -m ml.cv.compare_v4 --base                  # v2 baseline alone
  python -m ml.cv.compare_v4 --tag _v4b0 [--teacher]  → reports/v4/compare<tag>.json
v4 leaf probabilities are summed into the old classes; images without an old class (old_label = '') are left out. Both models: 4-view TTA, own temperature
(v4: fitted on `val` only; india_val is never used to fit anything)."""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
import timm
import torch

from ml.common.paths import MODELS, REPORTS, report_meta
from ml.cv.train_v4 import OUT, logits, spec

V = ("id", "h", "v", "r180")
CK = MODELS / "cv" / "ckpt"


def sets():
    iv = pd.read_csv(OUT / "india_val.csv", low_memory=False); va = pd.read_csv(OUT / "val.csv", low_memory=False)
    return {"india_val": iv, "val": va}


def old_metrics(P, df, oc):
    """P over the old classes `oc`; rows without an old answer are excluded."""
    m = df.old_label.fillna("").values != ""; P, d = P[m], df[m]
    y = np.array([oc.index(c) for c in d.old_label]); top = np.argsort(-P, 1, kind="stable")[:, :3]; hit = (top == y[:, None])
    s = oc.index("suspicious_lesion"); sus = y == s
    r = {"n": int(len(y)), "top1": float(hit[:, 0].mean()), "top3": float(hit.any(1).mean()), "nll": float(-np.log(np.clip(P[np.arange(len(y)), y], 1e-7, 1)).mean()),
         "suspicious_n": int(sus.sum()), "suspicious_recall_p15": float((P[sus, s] >= 0.15).mean()) if sus.any() else None,
         "flagged_p15_nonsuspicious": float((P[~sus, s] >= 0.15).mean())}
    # no-match is the easy "answer" for a 10-class model: also score only the images that have a real old class
    k = y != oc.index("other"); r["named_only"] = {"n": int(k.sum()), "top1": float(hit[k, 0].mean()), "top3": float(hit[k].any(1).mean())}
    return r


def blocks(P, df, oc):
    out = {"all": old_metrics(P, df, oc)}
    for k in sorted(df.source.unique()):
        m = (df.source == k).values
        if m.sum() >= 50 and (df.old_label[m].fillna("") != "").sum() >= 50:
            out[k] = old_metrics(P[m], df[m], oc)
    for t in ("fitz_1_2", "fitz_3_4", "fitz_5_6"):
        m = (df.tone == t).values
        if m.sum() >= 50:
            out[f"tone_{t}"] = old_metrics(P[m], df[m], oc)
    return out


def load_v4(tag):
    k = torch.load(CK / f"best{tag}.pt", map_location="cpu", weights_only=False)
    if k["arch"] == "monet":
        m = timm.create_model("vit_large_patch14_clip_quickgelu_224", pretrained=False, num_classes=len(k["classes"]), img_size=k["size"])
    elif k["arch"] == "medsiglip":
        m = timm.create_model("vit_so400m_patch14_siglip_384", pretrained=False, num_classes=len(k["classes"]), img_size=k["size"], act_layer="gelu_tanh")
    else: m = timm.create_model(k["arch"], pretrained=False, num_classes=len(k["classes"]), **({"img_size": k["size"]} if "vit" in k["arch"] or "eva" in k["arch"] else {}))
    m.load_state_dict(k["state_dict"]); return m.cuda().eval(), k


def leaf_metrics(P, df, c, classes, groups, G):
    y = np.array([classes.index(x) for x in df.cls]); top = np.argsort(-P, 1, kind="stable")[:, :3]; gy = G[y].argmax(1)
    return {"n": len(y), "leaf_top1": float((top[:, 0] == y).mean()), "leaf_top3": float((top == y[:, None]).any(1).mean()), "group_top1": float(((P @ G).argmax(1) == gy).mean()),
            "leaf_nll": float(-np.log(np.clip(P[np.arange(len(y)), y], 1e-7, 1)).mean())}


def fit_T(L, y):
    Ts = np.geomspace(0.4, 3.0, 80); y = torch.tensor(y)
    return float(min(Ts, key=lambda t: float(torch.nn.functional.cross_entropy(L / t, y))))


def main():
    a = argparse.ArgumentParser(); a.add_argument("--base", action="store_true"); a.add_argument("--tag", default=""); a.add_argument("--teacher", action="store_true"); a = a.parse_args()
    S = sets(); bp = REPORTS / "v4" / "compare_v2_base.json"
    from ml.cv.eval_cv import load_model
    m2, k2 = load_model(CK / "best.pt"); oc = list(k2["classes"])
    if a.base or not bp.exists():
        m2 = m2.cuda(); base = {}
        for s, d in S.items():
            base[s] = blocks((logits(m2, d, 384, views=V) / k2.get("temperature", 1.0)).softmax(1).numpy(), d, oc)
        bp.write_text(json.dumps({**report_meta(), **base}, indent=1)); print(json.dumps({s: base[s]["all"] for s in base}, indent=1))
        if a.base:
            return
    base = json.loads(bp.read_text())
    c, classes, groups, G = spec(); G = G.numpy(); m, k = load_v4(a.tag); M = np.zeros((len(classes), len(oc)), np.float64)
    for i, x in enumerate(classes):
        M[i, oc.index(c["old"][x])] = 1
    L = {s: logits(m, d, k["size"], mean=k["mean"], std=k["std"], views=V) for s, d in S.items()}
    T = fit_T(L["val"], [classes.index(x) for x in S["val"].cls]); P = {s: (l / T).softmax(1).numpy().astype(np.float64) for s, l in L.items()}
    new = {s: blocks(P[s] @ M, S[s], oc) for s in S}; leaf = {s: leaf_metrics(P[s], S[s], c, classes, groups, G) for s in S}
    B, N = lambda s, b, q: base[s][b][q], lambda s, b, q: new[s][b][q]
    d3 = N("india_val", "all", "top3") - B("india_val", "all", "top3")
    r = {"india_top3_gain": d3, "india_nll": [B("india_val", "all", "nll"), N("india_val", "all", "nll")],
         "suspicious_recall_p15_val": [B("val", "all", "suspicious_recall_p15"), N("val", "all", "suspicious_recall_p15")],
         "val_top3": [B("val", "all", "top3"), N("val", "all", "top3")], "scin_val_top3": [B("val", "scin", "top3"), N("val", "scin", "top3")]}
    if a.teacher:
        r["CV1_distil"] = bool(d3 >= 0.08)
    else:
        r |= {"a_india_top3_plus5": bool(d3 >= 0.05), "b_suspicious": bool(r["suspicious_recall_p15_val"][1] >= r["suspicious_recall_p15_val"][0] - 0.01),
              "c_nll": bool(r["india_nll"][1] < r["india_nll"][0]), "d_no_drop": bool(r["val_top3"][1] >= r["val_top3"][0] - 0.01 and r["scin_val_top3"][1] >= r["scin_val_top3"][0] - 0.01)}
        r["CV2_adopt"] = all(r[x] for x in ("a_india_top3_plus5", "b_suspicious", "c_nll", "d_no_drop")); r["group_top1_target_85"] = bool(leaf["india_val"]["group_top1"] >= 0.85)
    (REPORTS / "v4" / f"compare{a.tag}.json").write_text(json.dumps({**report_meta(), "arch": k["arch"], "temperature": T, "rule": r, "leaf": leaf, "v2": base, "v4_old_mapping": new}, indent=1))
    print(json.dumps({"rule": r, "leaf": leaf}, indent=1))


if __name__ == "__main__":
    main()
