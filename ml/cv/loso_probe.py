"""Leave-one-source-out on cached frozen teacher features (rule ND-loso, exploratory, CPU). python -m ml.cv.loso_probe dinov2b → reports/v5/loso_<k>.json"""
import json
import sys

import numpy as np
import pandas as pd
import torch

from ml.common.paths import PROCESSED, REPORTS, SEED, report_meta
from ml.cv.train_v4 import OUT, spec, weights
from ml.eval.scorecard import ci

EV = {"scin": "val", "dermacon_in": "india_val", "pad_ufes20": "val", "skindisnet": "val"}         # fitzpatrick17k: fitz_val has no cached features


def main(k):
    torch.set_num_threads(3); c, cl, groups, G = spec(); D = {s: pd.read_csv(OUT / f"{s}.csv", low_memory=False) for s in ("train", "val", "india_val")}; X = {}
    for s, d in D.items():
        z = np.load(PROCESSED / "v4" / f"feat_{k}_{s}.npz", allow_pickle=True); assert list(z["img"]) == d.img.tolist(), "stale features"; X[s] = torch.from_numpy(z["F"])          # float16 in RAM
    f = X["train"][::4].float(); mu, sd = f.mean(0), f.std(0) + 1e-5; tr = D["train"]; Y = torch.zeros(len(tr), len(cl)); ix = {x: i for i, x in enumerate(cl)}
    for r, s in enumerate(tr.soft):
        for q, v in json.loads(s).items(): Y[r, ix[q]] += v
    def fit(mask):
        rows = np.where(mask)[0]; w = torch.tensor(weights(tr[mask].reset_index(drop=True))[0]); torch.manual_seed(SEED); h = torch.nn.Linear(X["train"].shape[1], len(cl)); o = torch.optim.AdamW(h.parameters(), 1e-3, weight_decay=0.05); n = 1500
        for t in range(n):
            for g in o.param_groups: g["lr"] = 1e-3 * .5 * (1 + np.cos(np.pi * t / n))
            b = torch.from_numpy(rows[torch.multinomial(w, 256, replacement=True).numpy()]); x = torch.nn.functional.dropout((X["train"][b].float() - mu) / sd, .3)
            loss = -(Y[b] * h(x).log_softmax(1)).sum(1).mean(); o.zero_grad(); loss.backward(); o.step()
        return h
    def hits(h, src):
        d = D[EV[src]]; m = (d.source == src).values; y = torch.tensor([ix[q] for q in d.cls[m]])
        with torch.no_grad(): p = h((X[EV[src]][torch.from_numpy(np.where(m)[0])].float() - mu) / sd)
        return (p.topk(3, 1).indices == y[:, None]).any(1).numpy(), (p.argmax(1) == y).numpy(), pd.factorize(d.group_id[m])[0]
    full = fit(np.ones(len(tr), bool)); res = {}
    for s in EV:
        a3, a1, case = hits(full, s); b3, b1, _ = hits(fit((tr.source != s).values), s)
        res[s] = {"n_val": len(a3), "patients": int(case.max() + 1), "n_train_of_source": int((tr.source == s).sum()), "top3_with": float(a3.mean()), "top3_without": float(b3.mean()), "top1_with": float(a1.mean()), "top1_without": float(b1.mean()),
                  "top3_drop": ci(a3.astype(float) - b3.astype(float), case)}
        print(s, json.dumps(res[s]), flush=True)
    (REPORTS / "v5" / f"loso_{k}.json").write_text(json.dumps({**report_meta(), "rule": "ND-loso", "features": k, "note": "frozen features + linear head; some teachers may have seen public web images of these sources", "sources": res}, indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
