"""Concept head on the phone student's own features (rule V5-con): a linear layer on the pooled features, so it costs nothing on the phone and cannot change the leaf answers (the backbone stays frozen).
  python -m ml.cv.concept_head --tag _v5b0 → models/cv/concept_head<tag>.npz (only concepts that pass) + reports/v5/concept_head<tag>.json. DermaCon-IN train → india_val; no test set."""
import argparse
import json

import numpy as np
import pandas as pd
import torch
from PIL import Image

from ml.common.paths import MODELS, PROCESSED, REPO, REPORTS, SEED, report_meta
from ml.cv.compare_v4 import load_v4
from ml.cv.concepts import AUC, LOW, auroc
from ml.cv.train_v4 import tf_eval


@torch.no_grad()
def pooled(m, imgs, k):
    tf = tf_eval(k["size"], k["mean"], k["std"]); F = []
    for s in range(0, len(imgs), 32):
        x = torch.stack([tf(Image.open(REPO / p).convert("RGB")) for p in imgs[s:s + 32]]).cuda(); f = lambda z: m.forward_head(m.forward_features(z), pre_logits=True).float(); F.append(((f(x) + f(x.flip(-1)) + f(x.flip(-2)) + f(x.flip(-1, -2))) / 4).cpu())
    return torch.cat(F)


def main():
    a = argparse.ArgumentParser(); a.add_argument("--tag", required=True); tag = a.parse_args().tag; m, k = load_v4(tag); z = np.load(PROCESSED / "v4" / "concepts.npz", allow_pickle=True); al, el = list(z["names"]), list(z["eligible"]); ix = [al.index(c) for c in el]
    X = {s: pooled(m, list(z[f"img_{s}"]), k) for s in ("train", "india_val")}; Y = {s: torch.from_numpy(z[f"Y_{s}"][:, ix].astype(np.float32)) for s in X}; mu, sd = X["train"].mean(0), X["train"].std(0) + 1e-5; T = {s: (v - mu) / sd for s, v in X.items()}
    torch.manual_seed(SEED); h = torch.nn.Linear(mu.numel(), len(el)); o = torch.optim.AdamW(h.parameters(), 1e-3, weight_decay=0.3)
    for _ in range(600):
        b = torch.randint(0, len(T["train"]), (512,)); l = torch.nn.functional.binary_cross_entropy_with_logits(h(torch.nn.functional.dropout(T["train"][b], .3)), Y["train"][b]); o.zero_grad(); l.backward(); o.step()
    with torch.no_grad(): S = h(T["india_val"]).numpy()
    case = pd.factorize(z["case_india_val"])[0]; rows = [np.where(case == g)[0] for g in range(case.max() + 1)]; rng = np.random.default_rng(SEED); B = [np.concatenate([rows[g] for g in rng.integers(0, len(rows), len(rows))]) for _ in range(500)]; r, ship = {}, []
    for i, c in enumerate(el):
        v = Y["india_val"][:, i].numpy(); lo, hi = np.nanquantile([auroc(v[q], S[q, i]) for q in B], [.025, .975]); au = auroc(v, S[:, i]); ok = bool(au >= AUC and lo >= LOW); th = None
        if ok:                                                  # show a chip only when at least 60 % of the photos that get it really have the sign (india_val, ≥ 15 photos)
            t = np.sort(S[:, i])[::-1]; g = [x for n, x in enumerate(t, 1) if n >= 15 and v[S[:, i] >= x].mean() >= .6]; th = float(min(g)) if g else None
        r[c] = {"n_pos": int(v.sum()), "auroc": au, "ci95": [float(lo), float(hi)], "passes_V5_con": ok, "show_threshold": th, "shown_on": float((S[:, i] >= th).mean()) if th is not None else 0.0, "precision_when_shown": float(v[S[:, i] >= th].mean()) if th is not None else None}
        if ok and th is not None: ship.append(i)
    W = (h.weight.detach() / sd).numpy()[ship]; b0 = (h.bias.detach() - (h.weight.detach() * mu / sd).sum(1)).numpy()[ship]; chk = X["india_val"].numpy() @ W.T + b0; assert np.abs(chk - S[:, ship]).max() < 1e-3
    np.savez(MODELS / "cv" / f"concept_head{tag}.npz", W=W, b=b0, names=np.array([el[i] for i in ship]), thresholds=np.array([r[el[i]]["show_threshold"] for i in ship])); (REPORTS / "v5" / f"concept_head{tag}.json").write_text(json.dumps({**report_meta(), "rule": "V5-con", "ships": [el[i] for i in ship], "concepts": r}, indent=1))
    for c, v in sorted(r.items(), key=lambda t: -t[1]["auroc"]): print(f"{c:16s} n={v['n_pos']:4d} AUROC {v['auroc']:.3f} [{v['ci95'][0]:.3f},{v['ci95'][1]:.3f}] {'PASS' if v['passes_V5_con'] else '-'} shown {v['shown_on']:.2f} precision {v['precision_when_shown']}")


if __name__ == "__main__":
    main()
