"""E3 analysis: two-way (reader AND case) bootstrap of aided − unaided; harm; tone interaction; plus a size simulation. The statistician's mixed-effects logistic model
(reader + case random effects) is the registered primary analysis; this is the transparent check that needs no distributional assumption.
  python -m ml.study.analyse run key.csv answers_dir out.json      python -m ml.study.analyse power"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from ml.study.actions import RANK


def confirm(key: pd.DataFrame, pilot: bool) -> pd.DataFrame:
    """Main study: every case needs the co-investigator's confirmed action. The pilot may use the automatic draft, and says so."""
    c = key.confirmed_action.fillna("").astype(str) if "confirmed_action" in key else pd.Series("", index=key.index); by = key.confirmed_by.fillna("").astype(str) if "confirmed_by" in key else pd.Series("", index=key.index)
    if not pilot and (not c.isin(list(RANK)).all() or (by == "").any()): raise ValueError("main study: confirmed_action and confirmed_by are missing for some cases")
    return key.assign(action=c.where(c.isin(list(RANK)), key.action))


def table(key: pd.DataFrame, files: list[dict]) -> pd.DataFrame:
    k = key.set_index("id"); rows, seen = [], set()
    for f in files:
        for a in f["ans"]:
            t = (f["reader"], a["id"], bool(a["aided"]))
            if t in seen: raise ValueError(f"duplicate reading {t}")
            if a["id"] not in k.index or a["action"] not in RANK: raise ValueError(f"unknown case or action {a['id']} {a['action']}")
            seen.add(t); r = k.loc[a["id"]]
            rows.append({"reader": f["reader"], "group": f["group"], "case": a["id"], "aided": bool(a["aided"]), "session": f["session"], "ok": a["action"] == r.action, "under_urgent": r.action == "urgent" and a["action"] != "urgent", "is_urgent": r.action == "urgent",
                         "dx3": r.truth in a["dx"][:3], "sec": a["sec"], "conf": a["conf"], "ai_wrong": not bool(r.ai_top3_right), "tone": r.tone})
    return pd.DataFrame(rows)


def diff(d: pd.DataFrame, col: str, n=2000, seed=3407):
    """aided − unaided on cells read both ways; readers and cases resampled together (their products weight the cells)."""
    A, B = (d[d.aided == m].assign(v=d[col].astype(float)).pivot(index="reader", columns="case", values="v") for m in (True, False))
    R, C = A.index.intersection(B.index), A.columns.intersection(B.columns)
    if not len(R) or not len(C): return None
    X = (A.loc[R, C] - B.loc[R, C]).to_numpy(float); ok = np.isfinite(X); X0 = np.where(ok, X, 0); g = np.random.default_rng(seed)
    wr, wc = g.multinomial(len(R), np.full(len(R), 1 / len(R)), n).astype(float), g.multinomial(len(C), np.full(len(C), 1 / len(C)), n).astype(float)
    num, den = np.einsum("bi,ij,bj->b", wr, X0, wc), np.einsum("bi,ij,bj->b", wr, ok.astype(float), wc)
    with np.errstate(invalid="ignore", divide="ignore"): b = num / den
    a, u = A.loc[R, C].to_numpy(float)[ok], B.loc[R, C].to_numpy(float)[ok]
    return {"unaided": float(u.mean()), "aided": float(a.mean()), "diff": float(X[ok].mean()), "ci95": [float(v) for v in np.nanquantile(b, [.025, .975])], "readers": len(R), "cases": len(C), "readings": int(2 * ok.sum())}


def harm(d: pd.DataFrame):
    """When SkinNova was wrong (truth not in its top 3): correct unaided → wrong aided, and the reverse."""
    w = d[d.ai_wrong]; m = w[w.aided].merge(w[~w.aided], on=["reader", "case"], suffixes=("_a", "_u"))
    return {"pairs": len(m), "correct_to_wrong": float((m.ok_u & ~m.ok_a).mean()) if len(m) else None, "wrong_to_correct": float((~m.ok_u & m.ok_a).mean()) if len(m) else None}


def analyse(d: pd.DataFrame) -> dict:
    out = {"missing_or_unpaired_readings": int((d.groupby(["reader", "case"]).aided.nunique() < 2).sum())}
    for g in ["all"] + sorted(d.group.unique()):
        x = d if g == "all" else d[d.group == g]; u = x[x.is_urgent]
        out[g] = {"primary_correct_action": diff(x, "ok"), "safety_urgent_under_referred": diff(u, "under_urgent") if len(u) else None, "dx_in_top3": diff(x, "dx3"), "seconds": diff(x, "sec"), "harm_when_ai_wrong": harm(x),
                  "by_tone": {t: diff(x[x.tone == t], "ok") for t in sorted(x.tone.astype(str).unique())}}
    return out


def simulate(readers, cases, base=.45, effect=.10, sr=.5, sc=1.0, seed=0):
    g = np.random.default_rng(seed); lg = lambda p: np.log(p / (1 - p)); e = lg(base + effect) - lg(base); r, c = g.normal(0, sr, readers), g.normal(0, sc, cases); rows = []
    for m in (False, True):
        ok = g.random((readers, cases)) < 1 / (1 + np.exp(-(lg(base) + r[:, None] + c[None] + e * m))); rows.append(pd.DataFrame({"reader": np.repeat(range(readers), cases), "case": np.tile(range(cases), readers), "aided": m, "ok": ok.ravel()}))
    return pd.concat(rows, ignore_index=True)


def power():
    for n, c in ((8, 60), (8, 120), (10, 120), (24, 120)):
        for eff in (.05, .10, .15):
            R = [diff(simulate(n, c, effect=eff, seed=s), "ok", n=300) for s in range(120)]; print(f"readers {n:2d} cases {c:3d} true effect ≈ {eff:.2f}: power {np.mean([r['ci95'][0] > 0 for r in R]):.2f}", flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "power": power()
    else:
        k, d, o = sys.argv[2:5]; r = analyse(table(confirm(pd.read_csv(k), "--pilot" in sys.argv), [json.loads(p.read_text()) for p in sorted(Path(d).glob("*.json"))])); Path(o).write_text(json.dumps(r, indent=1)); print(json.dumps(r["all"], indent=1))
