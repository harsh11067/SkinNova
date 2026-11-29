"""CV1 candidates, cheap first look: frozen features + multinomial head, all on the same splits. Val only (india_val + val), test sets never read.
  python -m ml.cv.probe_teachers monet|dinov2b|dinov2l|biomedclip"""
import json
import sys

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from ml.common.paths import PROCESSED, REPO, REPORTS, report_meta
from ml.cv.dataset import center_square
from ml.cv.train_v4 import OUT, quick, spec, weights

CLIP = ((0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)); IN = ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))


def backbone(k):
    if k == "monet":
        from transformers import CLIPVisionModelWithProjection
        m = CLIPVisionModelWithProjection.from_pretrained("suinleelab/monet")
        return (lambda x: torch.cat([(o := m(x)).image_embeds, o.last_hidden_state[:, 0]], 1)), m, 224, CLIP
    import timm
    n = {"dinov2b": "vit_base_patch14_reg4_dinov2.lvd142m", "dinov2l": "vit_large_patch14_reg4_dinov2.lvd142m"}[k]
    m = timm.create_model(n, pretrained=True, num_classes=0, img_size=336)
    return (lambda x: (lambda f: torch.cat([f[:, 0], f[:, 5:].mean(1)], 1))(m.forward_features(x))), m, 336, IN


class D(Dataset):
    def __init__(s, imgs, size, ms): s.i, s.n, s.ms = imgs, size, ms
    def __len__(s): return len(s.i)
    def __getitem__(s, k):
        p = s.i[k]; im = center_square(Image.open(p if p.startswith("/") else REPO / p).convert("RGB")).resize((s.n, s.n), Image.BICUBIC)
        x = torch.from_numpy(np.asarray(im, np.float32).copy() / 255).permute(2, 0, 1)
        return (x - torch.tensor(s.ms[0])[:, None, None]) / torch.tensor(s.ms[1])[:, None, None]


@torch.no_grad()
def feats(k, df, name):
    out = PROCESSED / "v4" / f"feat_{k}_{name}.npz"
    if out.exists():
        z = np.load(out, allow_pickle=True)
        if list(z["img"]) == df.img.tolist():
            return z["F"].astype(np.float32)
    f, m, n, ms = backbone(k); m.eval().cuda().half(); R = []
    for x in DataLoader(D(df.img.tolist(), n, ms), 32, num_workers=3, multiprocessing_context="forkserver"):
        R.append(f(x.cuda().half()).float().cpu().half())
    F = torch.cat(R).numpy(); np.savez(out, F=F, img=df.img.values.astype(str)); del m; torch.cuda.empty_cache()
    return F.astype(np.float32)


def main(k):
    c, classes, groups, G = spec()
    dfs = {s: pd.read_csv(OUT / f"{s}.csv", low_memory=False) for s in ("train", "india_val", "val")}
    F = {s: torch.from_numpy(feats(k, d, s)) for s, d in dfs.items()}
    tr = dfs["train"]; mu, sd = F["train"].mean(0), F["train"].std(0) + 1e-5; F = {s: (f - mu) / sd for s, f in F.items()}
    Y = torch.zeros(len(tr), len(classes)); ix = {x: i for i, x in enumerate(classes)}
    for r, s in enumerate(tr.soft):
        for q, v in json.loads(s).items():
            Y[r, ix[q]] += v
    w = torch.tensor(weights(tr)[0]); torch.manual_seed(0)
    head = nn.Sequential(nn.Dropout(0.3), nn.Linear(F["train"].shape[1], len(classes))).cuda(); opt = torch.optim.AdamW(head.parameters(), 1e-3, weight_decay=0.05)
    X, Yc = F["train"].cuda(), Y.cuda(); steps = 6000
    for s in range(steps):
        for g in opt.param_groups: g["lr"] = 1e-3 * 0.5 * (1 + np.cos(np.pi * s / steps))
        b = torch.multinomial(w, 512, replacement=True).cuda()
        loss = -(Yc[b] * head(X[b]).log_softmax(1)).sum(1).mean(); opt.zero_grad(); loss.backward(); opt.step()
    head.eval(); res = {}
    with torch.no_grad():
        for s in ("india_val", "val"):
            res[s] = quick(head(F[s].cuda()).cpu(), dfs[s], classes, groups, G)
    p = REPORTS / "v4" / "probe_teachers.json"; rep = json.loads(p.read_text()) if p.exists() else {}
    rep[k] = {**report_meta(), **res}; p.write_text(json.dumps(rep, indent=1)); print(k, json.dumps(res))


if __name__ == "__main__":
    main(sys.argv[1])
