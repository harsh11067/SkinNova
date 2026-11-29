"""DDI (Stanford, biopsy-proven, Fitzpatrick I–VI): external safety test of the suspicious-lesion signal. Evaluation only.
Licence limits kept in code: read from the user's own copy in data/raw/ddi (git-ignored); no image or derived copy is written, printed or uploaded; the report holds counts and rates only.
Never used for training, thresholds, model selection or the reader study. Scored once per release candidate.
  python -m ml.eval.ddi --v2 | --tag _v4b0   → reports/v5/ddi_<tag>.json"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ml.common.paths import RAW, REPORTS, SEED, report_meta

ROOT = RAW / "ddi"; P_FLAG = 0.15; TONE = {"12": "I-II", "34": "III-IV", "56": "V-VI"}; N_EXPECTED = 656


def load(root: Path = ROOT) -> pd.DataFrame:
    f = sorted(root.rglob("*metadata*.csv"))
    if not f: raise SystemExit(f"DDI not found: put the images and the metadata CSV from Redivis into {root}")
    d = pd.read_csv(f[0]); d.columns = [c.strip().lower() for c in d.columns]; need = {"ddi_file", "skin_tone", "malignant", "disease"}
    if need - set(d.columns): raise SystemExit(f"DDI metadata columns differ: missing {sorted(need - set(d.columns))}, found {list(d.columns)}")
    files = {p.name.lower(): p for p in root.rglob("*") if p.suffix.lower() in (".png", ".jpg", ".jpeg")}; d["path"] = [str(files.get(str(x).lower(), "")) for x in d.ddi_file]
    d["malignant"] = d.malignant.map(lambda v: {"true": True, "1": True, "1.0": True, "false": False, "0": False, "0.0": False}.get(str(v).strip().lower())); d["tone"] = d.skin_tone.astype(str).str.replace(r"\.0$", "", regex=True).map(TONE)
    bad = {"missing images": int((d.path == "").sum()), "unreadable malignant": int(d.malignant.isna().sum()), "unknown tone": int(d.tone.isna().sum()), "duplicate files": int(d.ddi_file.duplicated().sum())}
    if any(bad.values()): raise SystemExit(f"DDI copy is incomplete, nothing scored: {bad}")
    return d.assign(malignant=d.malignant.astype(bool))


def auroc(y, s):
    r = pd.Series(s).rank().values; p, q = y.sum(), (~y).sum(); return float((r[y].sum() - p * (p + 1) / 2) / (p * q)) if p and q else None


def wilson(k, n, z=1.96):
    if not n: return None
    p = k / n; c = (p + z * z / (2 * n)) / (1 + z * z / n); h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n); return [float(c - h), float(c + h)]


def block(d, s):
    m = d.malignant.values; f = s >= P_FLAG
    return {"n": len(d), "malignant": int(m.sum()), "flagged_malignant": float(f[m].mean()) if m.any() else None, "ci95_wilson": wilson(int(f[m].sum()), int(m.sum())), "missed_malignant": int((~f & m).sum()),
            "flagged_benign": float(f[~m].mean()) if (~m).any() else None, "auroc": auroc(m, s)}


def report(d, s):
    r = {"all": block(d, s), **{f"tone_{t}": block(d[d.tone == t], s[(d.tone == t).values]) for t in TONE.values()}}; a, b = r["tone_I-II"]["flagged_malignant"], r["tone_V-VI"]["flagged_malignant"]
    g = np.random.default_rng(SEED); bs = []
    for _ in range(2000):                       # image bootstrap: DDI's public metadata has no patient id (570 patients, 656 images), so the interval is slightly too narrow
        i = g.integers(0, len(d), len(d)); m, t, f = d.malignant.values[i], d.tone.values[i], s[i] >= P_FLAG; x, y = m & (t == "I-II"), m & (t == "V-VI")
        if x.any() and y.any(): bs.append(f[x].mean() - f[y].mean())
    r["tone_gap_I-II_minus_V-VI"] = {"diff": None if a is None or b is None else a - b, "ci95": [float(v) for v in np.quantile(bs, [.025, .975])] if bs else None}
    return r


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--v2", action="store_true"); ap.add_argument("--tag", default=""); a = ap.parse_args(); out = REPORTS / "v5" / f"ddi_{'v2' if a.v2 else a.tag.strip('_')}.json"
    if out.exists(): raise SystemExit(f"{out.name} exists: DDI is scored once per candidate")
    from ml.cv.compare_v4 import CK, V, load_v4; from ml.cv.train_v4 import logits
    d = load(); x = d.assign(img=d.path)
    if a.v2:
        from ml.cv.eval_cv import load_model
        m, k = load_model(CK / "best.pt"); P = (logits(m.cuda(), x, 384, views=V) / k.get("temperature", 1.0)).softmax(1).numpy(); cl = list(k["classes"])
    else:
        m, k = load_v4(a.tag); T = json.loads((REPORTS / "v4" / f"compare{a.tag}.json").read_text())["temperature"]; P = (logits(m, x, k["size"], mean=k["mean"], std=k["std"], views=V) / T).softmax(1).numpy(); cl = k["classes"]
    r = report(d, P[:, cl.index("suspicious_lesion")].astype(float)); out.write_text(json.dumps({**report_meta(), "rule": "ND-ddi", "images": len(d), "complete_set": len(d) == N_EXPECTED, "threshold": P_FLAG, **r}, indent=1)); print(json.dumps(r, indent=1))
