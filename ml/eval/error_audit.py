"""Automatic error audit (rule ND-audit, docs/rules.md): causes come from expert metadata and measurements only; no human and no AI looks at a case.
  python -m ml.eval.error_audit data/processed/v5/preds/v4b0/india_val.csv v4b0      → reports/v5/error_audit_<tag>.json (counts only)"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

from ml.common.paths import REPO, REPORTS, report_meta

_L = """tinea: eczema_atopic contact_dermatitis psoriasis lichen_simplex_prurigo granulomatous candidiasis photodermatitis other_papulosquamous other_eczema other_fungal
psoriasis: eczema_atopic lichen_planus lichen_simplex_prurigo other_papulosquamous other_eczema keratosis_xerosis
vitiligo: other_pigmentary other_fungal other_eczema
scabies: eczema_atopic insect_bite lichen_simplex_prurigo folliculitis_boils contact_dermatitis
acne: rosacea folliculitis_boils other_appendages warts
urticaria: insect_bite drug_eruption other_reactive
bullous: drug_eruption other_bacterial other_viral contact_dermatitis insect_bite
benign_lesion: suspicious_lesion warts other_growths keratosis_xerosis
candidiasis: contact_dermatitis psoriasis other_eczema
lichen_planus: drug_eruption lichen_simplex_prurigo other_pigmentary
photodermatitis: other_autoimmune contact_dermatitis eczema_atopic other_pigmentary"""
LOOKALIKE = {frozenset((a.split(":")[0], b)) for a in _L.splitlines() for b in a.split(":")[1].split()}
BLUR_MIN, LUMA_MIN, LUMA_MAX, MIN_SIDE = 34.8, 41.0, 227.5, 224
INVEST = {"T": "add leaves / groups + open-set threshold", "Q": "capture guidance, burst, crop", "A": "hard pairs, concept heads, follow-up questions", "X": "data and model: teacher ensemble, unlabelled distillation"}


def bad_quality(path) -> bool:
    from PIL import Image
    from ml.eval.quality_gate import measures
    im = np.asarray(Image.open(path if str(path).startswith("/") else REPO / path).convert("RGB")); m = measures(im)
    return bool(m["blur"] < BLUR_MIN or m["luma"] < LUMA_MIN or m["luma"] > LUMA_MAX or min(im.shape[:2]) < MIN_SIDE)


def cause(y, said, certainty, bad_q, group) -> str:
    if certainty <= 4: return "U"
    if y.startswith("other_"): return "T"
    if bad_q: return "Q"
    if frozenset((y, said)) in LOOKALIKE: return "A-list"
    if group[y] == group[said]: return "A-group"
    return "X"


def _ci(a, b, case, n=2000, seed=3407):
    """Difference in error rate between boolean groups a and b (err, mask) with a patient bootstrap."""
    err, ma, mb = a, *b; G = case.max() + 1; k = np.random.default_rng(seed).integers(0, G, (n, G)); s = lambda v: np.bincount(case, v.astype(float), G)
    ea, na, eb, nb = s(err & ma), s(ma), s(err & mb), s(mb)
    with np.errstate(invalid="ignore", divide="ignore"):
        d = ea[k].sum(1) / na[k].sum(1) - eb[k].sum(1) / nb[k].sum(1)
    return {"diff": float(err[ma].mean() - err[mb].mean()), "ci95": [float(x) for x in np.nanquantile(d, [.025, .975])], "n": [int(ma.sum()), int(mb.sum())]}


def audit(d: pd.DataFrame, group: dict, bad: np.ndarray) -> dict:
    P = d[[c for c in d if c.startswith("p_")]]; said = [P.columns[k][2:] for k in P.values.argmax(1)]; y = d.y.tolist(); err = np.array([a != b for a, b in zip(y, said)]); case = pd.factorize(d.case_id.astype(str))[0]
    c = np.array([cause(a, b, t, q, group) if a != b else "" for a, b, t, q in zip(y, said, d.certainty, bad)]); E = int(err.sum()); C = int((~err).sum())
    flag = {"U": (d.certainty <= 4).values, "T": np.array([k.startswith("other_") for k in y]), "Q": np.asarray(bad)}
    comp = {k: {"share_of_errors": float(v[err].mean()), "share_of_correct": float(v[~err].mean()), "excess": float(v[err].mean() - v[~err].mean())} for k, v in flag.items()}
    cnt = {k: int((c == k).sum()) for k in ("U", "T", "Q", "A-list", "A-group", "X")}; A = (cnt["A-list"] + cnt["A-group"]) / E; X = cnt["X"] / E       # A and X exist only for errors: their excess is their share
    strength = {"T": comp["T"]["excess"], "Q": comp["Q"]["excess"], "A": A, "X": X}; top = max(strength, key=strength.get)
    pairs: dict = {}
    for a, b, k in zip(y, said, c):
        if k.startswith("A") or k == "X":
            pairs[f"{a} → {b}"] = pairs.get(f"{a} → {b}", 0) + 1
    r = {"n": len(d), "patients": int(case.max() + 1), "errors": E, "correct": C, "first_cause": cnt, "first_cause_share": {k: v / E for k, v in cnt.items()}, "feature_vs_correct": comp, "strength": strength, "biggest": top,
         "next_investment": INVEST[top], "common_pairs": dict(sorted(pairs.items(), key=lambda t: -t[1])[:15]), "D": "not measurable: DermaCon-IN has no device field", "L": "not separable from X without a human reader"}
    t = d.tone.astype(str).values
    if (t == "fitz_3").sum() >= 10 and (t == "fitz_5_6").sum() >= 10:
        r["S_error_rate_FST_V-VI_minus_III"] = _ci(err, (t == "fitz_5_6", t == "fitz_3"), case)
    return r


def main(csv, tag):
    from ml.common.paths import SPLITS
    d = pd.read_csv(csv, low_memory=False); g = json.loads((SPLITS / "v4" / "classes.json").read_text())["group"]; r = audit(d, g, np.array([bad_quality(p) for p in d.img]))
    (REPORTS / "v5" / f"error_audit_{tag}.json").write_text(json.dumps({**report_meta(), "rule": "ND-audit", "tag": tag, **r}, indent=1)); print(json.dumps(r, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:3])
