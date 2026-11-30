"""SkinNova-IN scorecard + release ladder (plan_v5 §2.7, §2.8, §3.1; rules V5-* in docs/rules.md). Needs numpy + pandas only, none of the training code, so a
partner can run it on their own data and send back the metrics JSON (no ids, no images; cells with n < 10 are suppressed).

Predictions CSV: case_id (patient), y (true leaf), optional tone / source, and one column p_<leaf> per leaf (rows sum to 1).
classes.json: {"classes": [...], "group": {leaf: group}}

  python ml/eval/scorecard.py score  preds.csv classes.json out.json [--select]      # --select: also chooses the selective thresholds (val sets only)
  python ml/eval/scorecard.py score  preds.csv classes.json out.json --thresholds val_out.json      # test sets: apply, never choose
  python ml/eval/scorecard.py ladder champion_dir challenger_dir classes.json out.json # dirs hold india_val.csv, val.csv, scin_val.csv … with the same rows
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

MIN_CELL, SEED, NB = 10, 3407, 2000
SAFE_LEAF, SAFE_P = "suspicious_lesion", 0.15
TARGET, MIN_COMMIT = 0.85, 50


def load(preds, classes):
    c = classes if isinstance(classes, dict) else json.loads(Path(classes).read_text())
    d = preds if isinstance(preds, pd.DataFrame) else pd.read_csv(preds, low_memory=False)
    cl = c["classes"]; P = d[[f"p_{k}" for k in cl]].to_numpy(np.float64)
    if not np.isfinite(P).all() or (P < 0).any() or not np.allclose(P.sum(1), 1, atol=1e-2):
        raise ValueError("probabilities must be finite, non-negative and sum to 1 per row")
    bad = set(d.y) - set(cl)
    if bad:
        raise ValueError(f"unknown labels: {sorted(bad)[:5]}")
    P = P / P.sum(1, keepdims=True); gs = sorted(set(c["group"][k] for k in cl))
    M = np.zeros((len(cl), len(gs))); M[np.arange(len(cl)), [gs.index(c["group"][k]) for k in cl]] = 1
    y = np.array([cl.index(k) for k in d.y]); g = M[y].argmax(1); PG = P @ M
    case = pd.factorize(d.case_id.astype(str))[0]
    return {"d": d, "cl": cl, "P": P, "PG": PG, "y": y, "g": g, "case": case, "gs": gs, "top": np.argsort(-P, 1, kind="stable")[:, :3]}


def boot_idx(case, n=NB, seed=SEED):
    """Patient (case) bootstrap: resample patients, take all their photos."""
    rng = np.random.default_rng(seed); G = case.max() + 1; rows = [np.where(case == k)[0] for k in range(G)]
    for _ in range(n):
        yield np.concatenate([rows[k] for k in rng.integers(0, G, G)])


def ci(v, case):
    """Mean of a per-photo array with a patient-bootstrap 95 % CI (vectorised: per-patient sums)."""
    v = np.asarray(v, float); G = case.max() + 1; s = np.bincount(case, v, G); m = np.bincount(case, minlength=G).astype(float)
    k = np.random.default_rng(SEED).integers(0, G, (NB, G)); b = s[k].sum(1) / m[k].sum(1)
    return {"value": float(v.mean()), "ci95": [float(np.quantile(b, .025)), float(np.quantile(b, .975))]}


def ece(conf, ok, bins=15):
    e, edges = 0.0, np.linspace(0, 1, bins + 1)
    for a, b in zip(edges[:-1], edges[1:]):
        m = (conf > a) & (conf <= b)
        if m.any():
            e += m.mean() * abs(conf[m].mean() - ok[m].mean())
    return float(e)


def risk_coverage(conf, ok):
    o = np.argsort(-conf, kind="stable"); acc = np.cumsum(ok[o]) / np.arange(1, len(ok) + 1)
    at = lambda c: float(acc[max(1, int(np.ceil(c * len(ok)))) - 1])
    return {"acc_at_50": at(.5), "acc_at_70": at(.7), "acc_at_90": at(.9), "aurc": float((1 - acc).mean()),
            "curve": [[round(float(c), 2), round(at(c), 4)] for c in np.linspace(.05, 1, 20)]}


def pick_t(conf, ok, target=TARGET, min_n=MIN_COMMIT):
    """Smallest threshold t with ≥ min_n photos at conf ≥ t and accuracy ≥ target; None = the mode stays off. Ties are kept whole."""
    best = None
    for t in np.unique(conf):
        m = conf >= t
        if m.sum() >= min_n and ok[m].mean() >= target:
            best = float(t); break
    return best


def modes(conf, gconf, tl, tg):
    leaf = conf >= tl if tl is not None else np.zeros(len(conf), bool)
    grp = ~leaf & (gconf >= tg) if tg is not None else np.zeros(len(conf), bool)
    return leaf, grp


def select(L, thresholds=None):
    P, PG, y, g, case = L["P"], L["PG"], L["y"], L["g"], L["case"]
    conf, ok = P.max(1), L["top"][:, 0] == y; gconf, gok = PG.max(1), PG.argmax(1) == g
    def choose(m):
        tl = pick_t(conf[m], ok[m]); rest = m & ~(conf >= tl) if tl is not None else m
        return tl, (pick_t(gconf[rest], gok[rest]) if rest.any() else None)
    def rep(leaf, grp):
        return {"leaf_share": float(leaf.mean()), "leaf_acc": float(ok[leaf].mean()) if leaf.any() else None, "group_share": float(grp.mean()),
                "group_acc": float(gok[grp].mean()) if grp.any() else None, "cant_tell_share": float((~leaf & ~grp).mean())}
    if thresholds:
        tl, tg = thresholds["t_leaf"], thresholds["t_group"]
        return {"t_leaf": tl, "t_group": tg, "applied": rep(*modes(conf, gconf, tl, tg))}
    tl, tg = choose(np.ones(len(y), bool)); rng = np.random.default_rng(SEED); fold = rng.integers(0, 5, case.max() + 1)[case]
    leaf, grp = np.zeros(len(y), bool), np.zeros(len(y), bool)
    for f in range(5):                                                    # headline: thresholds chosen on 4 folds of patients, scored on the 5th
        a, b = choose(fold != f); m = fold == f; x, z = modes(conf[m], gconf[m], a, b); leaf[m], grp[m] = x, z
    return {"t_leaf": tl, "t_group": tg, "cross_fitted": rep(leaf, grp), "in_sample_optimistic": rep(*modes(conf, gconf, tl, tg))}


def score(L, do_select=False, thresholds=None):
    d, cl, P, PG, y, g, case, top = (L[k] for k in ("d", "cl", "P", "PG", "y", "g", "case", "top"))
    h1, h3 = top[:, 0] == y, (top == y[:, None]).any(1); gk = PG.argmax(1) == g; conf = P.max(1)
    r = {"n": int(len(y)), "patients": int(case.max() + 1), "leaf_top1": ci(h1, case), "leaf_top3": ci(h3, case), "group_top1": ci(gk, case),
         "nll": ci(-np.log(np.clip(P[np.arange(len(y)), y], 1e-7, 1)), case), "ece": ece(conf, h1), "risk_coverage_leaf": risk_coverage(conf, h1),
         "risk_coverage_group": risk_coverage(PG.max(1), gk), "coverage_named_leaf": float(np.mean([not cl[k].startswith("other_") for k in y]))}
    if SAFE_LEAF in cl:
        s = cl.index(SAFE_LEAF); m = y == s; r["suspicious"] = {"n": int(m.sum()), "recall_p15": float((P[m, s] >= SAFE_P).mean()) if m.sum() >= MIN_CELL else None,
                                                             "flagged_others_p15": float((P[~m, s] >= SAFE_P).mean()) if (~m).sum() >= MIN_CELL else None}
    def by(col):
        o = {}
        for k in sorted(d[col].fillna("unknown").astype(str).unique()):
            m = (d[col].fillna("unknown").astype(str) == k).values
            if m.sum() >= MIN_CELL:
                o[k] = {"n": int(m.sum()), "leaf_top1": float(h1[m].mean()), "leaf_top3": float(h3[m].mean()), "group_top1": float(gk[m].mean()), "ece": ece(conf[m], h1[m])}
        return o
    for col in ("tone", "source"):
        if col in d:
            r[f"by_{col}"] = by(col)
    r["per_class"] = {cl[k]: {"n": int((y == k).sum()), "recall_top1": float(h1[y == k].mean()), "recall_top3": float(h3[y == k].mean()),
                              "precision": float((y[top[:, 0] == k] == k).mean()) if (top[:, 0] == k).sum() >= MIN_CELL else None}
                      for k in range(len(cl)) if (y == k).sum() >= MIN_CELL}
    pairs = {}
    for a, b in zip(y[~h1], top[~h1, 0]):
        pairs[(a, b)] = pairs.get((a, b), 0) + 1
    r["confusions"] = [{"true": cl[a], "said": cl[b], "n": n, "share_of_true": float(n / (y == a).sum())} for (a, b), n in sorted(pairs.items(), key=lambda t: -t[1]) if n >= MIN_CELL][:20]
    if do_select or thresholds:
        r["selective"] = select(L, thresholds)
    return r


def tone_gap(L, light, dark):
    t = L["d"].tone.fillna("unknown").astype(str).values if "tone" in L["d"] else None
    if t is None:
        return None
    h3 = (L["top"] == L["y"][:, None]).any(1); a, b = np.isin(t, light), np.isin(t, dark)
    return float(h3[a].mean() - h3[b].mean()) if a.sum() >= MIN_CELL and b.sum() >= MIN_CELL else None


def paired(Lo, Ln, fo, fn):
    """Paired patient-bootstrap of mean(fn - fo)."""
    v = fn.astype(float) - fo.astype(float); r = ci(v, Lo["case"]); G = Lo["case"].max() + 1
    s = np.bincount(Lo["case"], v, G); m = np.bincount(Lo["case"], minlength=G).astype(float); k = np.random.default_rng(SEED).integers(0, G, (NB, G))
    return {"gain": r["value"], "ci95": r["ci95"], "p_gain_gt_0": float(((s[k].sum(1) / m[k].sum(1)) > 0).mean()), "ci_excludes_0": bool(r["ci95"][0] > 0 or r["ci95"][1] < 0)}


def ladder(old: dict, new: dict, gap_of: dict | None = None, fixtures_under_triage: int | None = None, parity_ok: bool | None = None, latency_ok: bool | None = None) -> dict:
    """plan_v5 §2.8 items 1–5. old / new: {set: load(...)} with identical rows. Anything not measured counts as NOT passed (None), never as passed."""
    for s in old:
        if s not in new or len(old[s]["y"]) != len(new[s]["y"]) or (old[s]["y"] != new[s]["y"]).any() or (old[s]["case"] != new[s]["case"]).any():
            raise ValueError(f"{s}: champion and challenger must be scored on the same rows")
    h3 = lambda L: (L["top"] == L["y"][:, None]).any(1); gk = lambda L: L["PG"].argmax(1) == L["g"]; a70 = lambda L: risk_coverage(L["P"].max(1), L["top"][:, 0] == L["y"])["acc_at_70"]
    o, n = old["india_val"], new["india_val"]; top3 = paired(o, n, h3(o), h3(n)); grp = paired(o, n, gk(o), gk(n)); d70 = a70(n) - a70(o); eps = 1e-9
    i1 = top3["gain"] >= 0.01 - eps or (top3["gain"] >= -0.003 - eps and (grp["gain"] >= 0.02 - eps or d70 >= 0.02 - eps))
    sv = "val" if "val" in old else None; rec, missed, i2 = None, None, None
    if sv and SAFE_LEAF in o["cl"]:
        s = o["cl"].index(SAFE_LEAF); m = old[sv]["y"] == s
        if m.sum() >= MIN_CELL:
            a, b = old[sv]["P"][m, s] >= SAFE_P, new[sv]["P"][m, s] >= SAFE_P; rec = [float(a.mean()), float(b.mean())]; missed = int((a & ~b).sum())
            i2 = None if fixtures_under_triage is None else bool(rec[1] >= rec[0] - 0.005 - eps and fixtures_under_triage == 0)
    gaps, i3 = {}, None
    for s, (lt, dk) in (gap_of or {"india_val": (["fitz_3"], ["fitz_5_6"])}).items():
        if s in old:
            gaps[s] = [tone_gap(old[s], lt, dk), tone_gap(new[s], lt, dk)]
    got = [g for g in gaps.values() if None not in g]
    if got:
        i3 = all(b <= a + eps for a, b in got)          # V5-tone as committed: gap = light minus dark, signed; being better on dark skin is not a failure
    cont = {s: float(h3(new[s]).mean() - h3(old[s]).mean()) for s in old if s != "india_val"}; i4 = all(v >= -0.01 - eps for v in cont.values()) if cont else None
    i5 = None if parity_ok is None or latency_ok is None else bool(parity_ok and latency_ok)
    items = {"1_accuracy": bool(i1), "2_safety": i2, "3_tone": i3, "4_continuity": i4, "5_device": i5}
    return {"replace_champion": all(v is True for v in items.values()), "items": items, "not_measured": [k for k, v in items.items() if v is None],
            "india_val_top3": top3, "india_val_group": grp, "acc_at_70_gain": d70, "suspicious_recall_p15": rec, "suspicious_newly_missed": missed, "tone_gap_top3": gaps, "continuity_top3": cont}


def main():
    ap = argparse.ArgumentParser(); sp = ap.add_subparsers(dest="cmd", required=True)
    a = sp.add_parser("score"); a.add_argument("preds"); a.add_argument("classes"); a.add_argument("out"); a.add_argument("--select", action="store_true"); a.add_argument("--thresholds", default="")
    b = sp.add_parser("ladder"); b.add_argument("champion"); b.add_argument("challenger"); b.add_argument("classes"); b.add_argument("out")
    b.add_argument("--under-triage", type=int, default=None); b.add_argument("--parity", choices=("pass", "fail")); b.add_argument("--latency", choices=("pass", "fail"))
    x = ap.parse_args()
    if x.cmd == "score":
        th = json.loads(Path(x.thresholds).read_text())["selective"] if x.thresholds else None
        r = score(load(x.preds, x.classes), x.select and th is None, th)
    else:
        S = [p.stem for p in sorted(Path(x.champion).glob("*.csv"))]; f = {"pass": True, "fail": False, None: None}
        r = ladder({s: load(Path(x.champion) / f"{s}.csv", x.classes) for s in S}, {s: load(Path(x.challenger) / f"{s}.csv", x.classes) for s in S},
                   fixtures_under_triage=x.under_triage, parity_ok=f[x.parity], latency_ok=f[x.latency])
    Path(x.out).write_text(json.dumps(r, indent=1)); print(json.dumps({k: r[k] for k in list(r)[:6]}, indent=1))


if __name__ == "__main__":
    main()
