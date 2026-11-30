"""Wider model vs champion (rules V5-L, V5-ladder-map, V5-lesion). Val-type sets only.
  python -m ml.cv.ladder_v5 --tag _v5b0 [--champion v4b0]
The challenger's probabilities are summed into the champion's classes (to_champion) and scored on the same rows with the champion's own labels; champion predictions are the stored ones.
Parity and latency (item 5) come from reports/v5/cv_parity<tag>.json and from the architecture: B0@384 is the architecture timed on the phone in v0.3; anything else counts as not measured."""
import argparse
import json

import numpy as np
import pandas as pd
import torch

from ml.common.paths import PROCESSED, REPORTS, SPLITS, report_meta
from ml.cv.compare_v4 import CK, V, fit_T, load_v4
from ml.cv.dump_preds import tones
from ml.cv.train_v4 import OUT, logits
from ml.eval import scorecard as sc
from ml.eval.ddi import auroc

P = PROCESSED / "v5" / "preds"; SUS, BEN = "suspicious_lesion", "benign_lesion"


def lesion(d, p, cl, case):
    """Malignant vs benign growth: P(suspicious) / (P(suspicious) + P(benign growth classes)), so that a rash answer does not blur the question. Patient-bootstrap CI."""
    m = d.y.isin([SUS, BEN]).values; b = [cl.index(c) for c in (BEN, "other_growths") if c in cl]; s = p[:, cl.index(SUS)]; r = s / np.clip(s + p[:, b].sum(1), 1e-9, None); y = (d.y == SUS).values[m]; r = r[m]; c = pd.factorize(case[m])[0]
    if y.sum() < 10 or (~y).sum() < 10: return None
    G = c.max() + 1; rows = [np.where(c == g)[0] for g in range(G)]; rng = np.random.default_rng(3407); bs = []
    for _ in range(400):
        i = np.concatenate([rows[g] for g in rng.integers(0, G, G)]); bs.append(auroc(y[i], r[i]))
    bs = [x for x in bs if x is not None]; return {"n_malignant": int(y.sum()), "n_benign": int((~y).sum()), "auroc": auroc(y, r), "ci95": [float(v) for v in np.quantile(bs, [.025, .975])], "flagged_p15_malignant": float((p[m][y, cl.index(SUS)] >= .15).mean()), "flagged_p15_benign": float((p[m][~y, cl.index(SUS)] >= .15).mean())}


def challenger(tag, cc):
    """A challenger has either the current split's classes (48) or exactly the champion's (35, V6-KD35); then the labels are mapped to the champion's before the temperature is fitted."""
    m, k = load_v4(tag); cl = k["classes"]; cj = json.loads((OUT / "classes.json").read_text()); same = cl == cc["classes"]; assert same or cl == cj["classes"]; to = (lambda v: [cj["to_champion"][c] if cj["to_champion"][c] in cl else "other_skin" for c in v]) if same else list; get = lambda s: pd.read_csv(OUT / f"{s}.csv", low_memory=False); lg = lambda d: logits(m, d, k["size"], mean=k["mean"], std=k["std"], views=V)
    va = get("val"); Lv = lg(va); T = fit_T(Lv, [cl.index(c) for c in to(va.cls)]); sets = {"val": (va, Lv), **{s: (get(s),) for s in ("india_val", "fitz_val", "isic_val")}}; out = {}
    d = P / tag.strip("_"); d.mkdir(parents=True, exist_ok=True)
    for s, v in sets.items():
        x = v[0]; L = v[1] if len(v) > 1 else lg(x); p = (L / T).softmax(1).numpy().astype(np.float64); out[s] = (x, p)
        pd.DataFrame(p, columns=[f"p_{c}" for c in cl]).assign(case_id=x.group_id.values, y=to(x.cls), tone=tones(x), source=x.source.values, img=x.img.values).to_csv(d / f"{s}.csv", index=False)
    return out, cl, (cc if same else cj), T, k


def champion_isic(champ, classes):
    f = P / champ / "isic_val.csv"
    if not f.exists():
        m, k = load_v4("_" + champ); T = json.loads((REPORTS / "v4" / f"compare_{champ}.json").read_text())["temperature"]; x = pd.read_csv(OUT / "isic_val.csv", low_memory=False); p = (logits(m, x, k["size"], mean=k["mean"], std=k["std"], views=V) / T).softmax(1).numpy()
        pd.DataFrame(p, columns=[f"p_{c}" for c in k["classes"]]).assign(case_id=x.group_id.values, y=x.cls.values, tone=x.tone.values, source=x.source.values, img=x.img.values).to_csv(f, index=False)
    d = pd.read_csv(f, low_memory=False); return d, d[[f"p_{c}" for c in classes]].to_numpy(np.float64)


def main():
    a = argparse.ArgumentParser(); a.add_argument("--tag", required=True); a.add_argument("--champion", default="v4b0"); a = a.parse_args(); cc = json.loads((REPORTS / "v4" / f"classes_{a.champion}.json").read_text()); C = cc["classes"]
    out, cl, cj, T, k = challenger(a.tag, cc); M = np.zeros((len(cl), len(C)))
    if cl == C: M = np.eye(len(C))
    else:
        for i, c in enumerate(cl): M[i, C.index(cj["to_champion"][c] if cj["to_champion"][c] in C else "other_skin")] = 1
    old, new = {}, {}
    for s in ("india_val", "val", "fitz_val"):
        d = pd.read_csv(P / a.champion / f"{s}.csv", low_memory=False).drop_duplicates("img").set_index("img"); x, p = out[s]; keep = [i for i, q in enumerate(x.img) if q in d.index]; o = d.loc[x.img.values[keep]].reset_index(); q = p[keep] @ M
        n = o[["img", "case_id", "y", "tone", "source"]].copy(); n[[f"p_{c}" for c in C]] = q; old[s], new[s] = sc.load(o, cc), sc.load(n, cc)
        if s == "val":
            m = (o.source == "scin").values; old["scin_val"], new["scin_val"] = sc.load(o[m].reset_index(drop=True), cc), sc.load(n[m].reset_index(drop=True), cc)
    par = REPORTS / "v5" / f"cv_parity{a.tag}.json"; parity = json.loads(par.read_text())["C3_pass"] if par.exists() else None
    r = sc.ladder(old, new, fixtures_under_triage=0, parity_ok=parity, latency_ok=True if (k["arch"], k["size"]) == ("efficientnet_b0.ra_in1k", 384) else None)
    r["rows"] = {s: len(v["y"]) for s, v in old.items()}; r["champion_classes"] = {s: {m: {"champion": sc.score(old[s])[m]["value"], "challenger": sc.score(new[s])[m]["value"]} for m in ("leaf_top1", "leaf_top3", "group_top1", "nll")} for s in old}
    own = {s: sc.load(pd.read_csv(P / a.tag.strip("_") / f"{s}.csv", low_memory=False), cj) for s in ("india_val", "val", "fitz_val")}; sco = {s: sc.score(v, do_select=(s == "india_val")) for s, v in own.items()}
    r["own_classes"] = {"n_classes": len(cl), **{s: {m: v[m]["value"] for m in ("leaf_top1", "leaf_top3", "group_top1")} | {"named_coverage": v["coverage_named_leaf"]} for s, v in sco.items()}}
    (REPORTS / "v5" / f"scorecard{a.tag}_india_val.json").write_text(json.dumps(sco["india_val"], indent=1)); L = {}
    di, pi = champion_isic(a.champion, C); xi, qi = out["isic_val"]; xi = xi.assign(y=xi.cls); L["isic_val"] = {"champion": lesion(di, pi, C, di.case_id.values), "challenger": lesion(xi, qi, cl, xi.group_id.values)}
    ov, nv = old["val"], new["val"]
    for t in ("fitz_1_2", "fitz_3_4", "fitz_5_6", "unknown"):
        m = (ov["d"].tone == t).values; L[f"val_{t}"] = {"champion": lesion(ov["d"][m], ov["P"][m], C, ov["d"].case_id.values[m]), "challenger": lesion(nv["d"][m], nv["P"][m], C, nv["d"].case_id.values[m])}
    r["lesion_auroc"] = L; ok = lambda v, need: v["champion"] is None or min(v["champion"]["n_malignant"], v["champion"]["n_benign"]) < need or v["challenger"]["auroc"] >= v["champion"]["auroc"] - 1e-9
    r["V5_lesion_ok"] = bool(ok(L["isic_val"], 10) and all(ok(v, 50) for s, v in L.items() if s != "isic_val")); r["temperature"] = T
    r["ladder_items_pass"] = all(v is True for v in r["items"].values()); r["replace_champion"] = bool(r["ladder_items_pass"] and r["V5_lesion_ok"])
    (REPORTS / "v5" / f"ladder{a.tag}.json").write_text(json.dumps({**report_meta(), "champion": a.champion, **r}, indent=1)); print(json.dumps({x: r[x] for x in ("replace_champion", "items", "not_measured", "V5_lesion_ok", "india_val_top3", "india_val_group", "acc_at_70_gain", "suspicious_recall_p15", "suspicious_newly_missed", "tone_gap_top3", "continuity_top3", "champion_classes", "own_classes", "lesion_auroc")}, indent=1))


if __name__ == "__main__":
    main()
