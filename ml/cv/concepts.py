"""Lesion concepts from DermaCon-IN descriptors (plan_v5 §2.4, rule V5-con).
  python -m ml.cv.concepts table             → reports/v5/concepts.json (counts, eligibility) + data/processed/v4/concepts.npz
  python -m ml.cv.concepts probe monet       → exploratory: frozen features (already cached), logistic heads, AUROC on india_val with patient-bootstrap CI (CPU)
A photo without a descriptor is a negative for it (DermaCon-IN lists what the dermatologist saw). Nothing here reads a test set."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from ml.common.paths import PROCESSED, RAW, REPORTS, SEED, SPLITS, report_meta

MERGE = {"white (hypopigmentation)": "hypopigmented", "pigmented": "hyperpigmented", "brown (hyperpigmentation)": "hyperpigmented", "erythema": "redness", "hyperkeratotic plaques": "thick_scale",
         "purpura/petechiae": "purpura", "discolored nail": "discoloured_nail", "hair patch": "hair_patch"}
MIN_TR, MIN_VAL, AUC, LOW = 100, 20, 0.80, 0.75


def names(s):
    return sorted({MERGE.get(t, t).replace(" ", "_").replace("-", "_").replace("/", "_") for t in (x.strip().lower() for x in str(s).split(",")) if t and t != "nan"})


def table():
    m = pd.read_csv(RAW / "dermacon_in" / "Skin_Metadata.csv"); m["stem"] = m.Image_name.str.rsplit(".", n=1).str[0]; desc = dict(zip(m.stem, m.Descriptors.map(names)))
    S = {}
    for s in ("train", "india_val"):
        d = pd.read_csv(SPLITS / "v4" / f"{s}.csv", low_memory=False); d = d[d.source == "dermacon_in"].reset_index(drop=True); d["stem"] = d.path.map(lambda p: Path(p).stem)
        assert d.stem.isin(desc).all(), "a DermaCon-IN image has no metadata row"
        S[s] = d
    al = sorted({c for s in S.values() for k in s.stem for c in desc[k]}); Y = {s: np.array([[c in desc[k] for c in al] for k in d.stem], np.uint8) for s, d in S.items()}
    n = {c: [int(Y["train"][:, i].sum()), int(Y["india_val"][:, i].sum())] for i, c in enumerate(al)}
    el = [c for c in al if n[c][0] >= MIN_TR and n[c][1] >= MIN_VAL]
    np.savez(PROCESSED / "v4" / "concepts.npz", names=np.array(al), eligible=np.array(el), **{f"Y_{s}": Y[s] for s in Y}, **{f"img_{s}": S[s].img.values.astype(str) for s in S}, case_india_val=S["india_val"].group_id.values.astype(str))
    (REPORTS / "v5").mkdir(exist_ok=True)
    (REPORTS / "v5" / "concepts.json").write_text(json.dumps({**report_meta(), "rule": "V5-con", "images": {s: len(d) for s, d in S.items()}, "counts_train_val": n, "eligible": el, "no_label_in_dermacon": ["ring/annular"]}, indent=1))
    print("eligible", len(el), {c: n[c] for c in el})


def auroc(y, s):
    r = pd.Series(s).rank().values; p = y.sum(); q = len(y) - p
    return float((r[y == 1].sum() - p * (p + 1) / 2) / (p * q)) if p and q else float("nan")


def probe(k):
    import torch
    torch.set_num_threads(2); torch.manual_seed(SEED); z = np.load(PROCESSED / "v4" / "concepts.npz", allow_pickle=True); al, el = list(z["names"]), list(z["eligible"]); ix = [al.index(c) for c in el]; X, Y = {}, {}
    for s in ("train", "india_val"):
        f = np.load(PROCESSED / "v4" / f"feat_{k}_{s}.npz", allow_pickle=True); spl = pd.read_csv(SPLITS / "v4" / f"{s}.csv", usecols=["img"]).img.tolist()
        assert list(f["img"]) == spl, "features belong to an older split"
        pos = {p: i for i, p in enumerate(f["img"])}; X[s] = f["F"][[pos[p] for p in z[f"img_{s}"]]].astype(np.float32); Y[s] = z[f"Y_{s}"][:, ix].astype(np.float32)
    mu, sd = X["train"].mean(0), X["train"].std(0) + 1e-5; T = {s: torch.from_numpy((x - mu) / sd) for s, x in X.items()}; y = torch.from_numpy(Y["train"])
    h = torch.nn.Linear(T["train"].shape[1], len(el)); o = torch.optim.AdamW(h.parameters(), 1e-3, weight_decay=0.3)
    for st in range(600):
        b = torch.randint(0, len(y), (512,)); loss = torch.nn.functional.binary_cross_entropy_with_logits(h(torch.nn.functional.dropout(T["train"][b], 0.3)), y[b]); o.zero_grad(); loss.backward(); o.step()
    with torch.no_grad():
        S = h(T["india_val"]).numpy()
    case = pd.factorize(z["case_india_val"])[0]; rows = [np.where(case == g)[0] for g in range(case.max() + 1)]; rng = np.random.default_rng(SEED); res = {}
    BI = [np.concatenate([rows[g] for g in rng.integers(0, len(rows), len(rows))]) for _ in range(500)]
    for i, c in enumerate(el):
        v = Y["india_val"][:, i]; b = np.array([auroc(v[q], S[q, i]) for q in BI]); lo, hi = np.nanquantile(b, [.025, .975])
        res[c] = {"n_pos": int(v.sum()), "auroc": auroc(v, S[:, i]), "ci95": [float(lo), float(hi)], "meets_V5_con_numbers": bool(auroc(v, S[:, i]) >= AUC and lo >= LOW)}
    (REPORTS / "v5" / f"concept_probe_{k}.json").write_text(json.dumps({**report_meta(), "note": "exploratory frozen-feature probe; the shipping gate is on the attached heads", "concepts": res}, indent=1))
    for c, r in sorted(res.items(), key=lambda t: -t[1]["auroc"]):
        print(f"{c:18s} n={r['n_pos']:4d} AUROC {r['auroc']:.3f} [{r['ci95'][0]:.3f}, {r['ci95'][1]:.3f}] {'ok' if r['meets_V5_con_numbers'] else '-'}")


if __name__ == "__main__":
    table() if sys.argv[1] == "table" else probe(sys.argv[2])
