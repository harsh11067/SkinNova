"""CV5 (open-set: can the model tell a condition outside its list?) and CV6 (zoom-crop TTA) for an adopted student. Val-type sets only.
CV5 negatives are 97 % Fitzpatrick17k atlas photos, so the fair comparison is against fitz_val (same source); the mixed comparison would reward telling atlas from phone photos apart.
CV6 zooms at the photo centre (no tap exists in the data): 1×, 1.5×, 2× averaged with the 4-view mean.  python -m ml.cv.cv56 --tag _v4b0"""
import argparse
import json

import numpy as np
import pandas as pd
import torch
from PIL import Image

from ml.common.paths import REPO, REPORTS, report_meta
from ml.cv.compare_v4 import V, load_v4
from ml.cv.dataset import center_square
from ml.cv.train_v4 import OUT, logits
from ml.eval.ddi import auroc
from ml.eval.scorecard import ci


@torch.no_grad()
def zoom(m, d, k, z):
    mean, std = (torch.tensor(k[n]).view(3, 1, 1) for n in ("mean", "std")); L = []; P = [p if p.startswith("/") else str(REPO / p) for p in d.img]; S = k["size"]
    for s in range(0, len(P), 32):
        X = []
        for p in P[s:s + 32]:
            im = center_square(Image.open(p).convert("RGB")); w = im.width; c = int(w / z); o = (w - c) // 2; X.append((torch.from_numpy(np.asarray(im.crop((o, o, o + c, o + c)).resize((S, S), Image.BILINEAR), np.float32) / 255).permute(2, 0, 1) - mean) / std)
        x = torch.stack(X).cuda(); o = 0
        for v in V: o = o + m(x if v == "id" else x.flip(-1) if v == "h" else x.flip(-2) if v == "v" else x.flip(-1, -2)).float()
        L.append((o / 4).cpu())
    return torch.cat(L)


def main():
    a = argparse.ArgumentParser(); a.add_argument("--tag", required=True); tag = a.parse_args().tag; m, k = load_v4(tag); cl = k["classes"]; get = lambda s: pd.read_csv(OUT / f"{s}.csv", low_memory=False); lg = lambda d: logits(m, d, k["size"], mean=k["mean"], std=k["std"], views=V); r = {}
    os_, fv, iv = get("openset"), get("fitz_val"), get("india_val"); os_ = os_[os_.source == "fitzpatrick17k"]; Lo, Lf, Li = lg(os_), lg(fv), lg(iv)
    known = ~fv.cls.str.startswith("other_").values; f = {"energy": lambda L: torch.logsumexp(L, 1).numpy(), "max_prob": lambda L: L.softmax(1).max(1).values.numpy()}
    for n, g in f.items(): r[f"CV5_{n}_auroc_known_vs_heldout_same_source"] = auroc(np.r_[np.ones(known.sum(), bool), np.zeros(len(os_), bool)], np.r_[g(Lf)[known], g(Lo)])
    r["CV5_n"] = [int(known.sum()), len(os_)]; r["CV5_pass_0.80"] = bool(r["CV5_energy_auroc_known_vs_heldout_same_source"] >= .8)
    y = torch.tensor([cl.index(c) for c in iv.cls]); case = pd.factorize(iv.group_id)[0]; t3 = lambda L: (L.topk(3, 1).indices == y[:, None]).any(1).numpy().astype(float); base = t3(Li); r["CV6_top3_base"] = float(base.mean())
    for zs in ((1.5,), (2.0,), (1.5, 2.0)): r[f"CV6_gain_1x+{'+'.join(map(str, zs))}"] = ci(t3((Li + sum(zoom(m, iv, k, z) for z in zs)) / (1 + len(zs))) - base, case)
    r["CV6_pass_plus2"] = any(v["value"] >= .02 for q, v in r.items() if q.startswith("CV6_gain")); (REPORTS / "v5" / f"cv56{tag}.json").write_text(json.dumps({**report_meta(), **r}, indent=1)); print(json.dumps(r, indent=1))


if __name__ == "__main__":
    main()
