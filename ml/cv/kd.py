"""Distillation inputs and loss (rules.md V6-KD). Reads the files teacher_logits.py writes (img_<split>, L_<split>); several teachers are averaged as probabilities at T."""
import numpy as np
import torch
import torch.nn.functional as F

T = 2.0


def soft(L, t=T):
    z = np.asarray(L, np.float64) / t; z -= z.max(1, keepdims=True); p = np.exp(z); return p / p.sum(1, keepdims=True)


def targets(files, classes, imgs, split):
    """(len(imgs), C) float32 teacher probabilities in the order of imgs. Any missing photo, other class list, duplicate or non-finite row is an error: nothing is filled in."""
    out = np.zeros((len(imgs), len(classes)))
    for f in files:
        z = np.load(f, allow_pickle=False)
        if list(z["classes"]) != list(classes): raise ValueError(f"{f}: other classes")
        im, L = z[f"img_{split}"], z[f"L_{split}"]
        if L.shape != (len(im), len(classes)) or not np.isfinite(L).all(): raise ValueError(f"{f}: bad logits")
        ix = {p: i for i, p in enumerate(im.tolist())}
        if len(ix) != len(im): raise ValueError(f"{f}: a photo occurs twice")
        miss = [p for p in imgs if p not in ix]
        if miss: raise ValueError(f"{f}: {len(miss)} photos without teacher output")
        out += soft(L[[ix[p] for p in imgs]])
    return (out / len(files)).astype(np.float32)


def loss(o, y, q, G, alpha, smooth=0.05, sw=None):
    """o logits; y one-hot (an all-zero row = unlabelled photo: teacher only, no invented label); q teacher probabilities at T."""
    lp = o.log_softmax(1); has = (y.sum(1) > 0).float(); ys = (1 - smooth) * y + smooth / y.shape[1]
    hard = -(ys * lp).sum(1) + 0.3 * -((ys @ G) * torch.log((lp.exp() @ G).clamp_min(1e-7))).sum(1)
    kl = T * T * F.kl_div((o / T).log_softmax(1), q, reduction="none").sum(1)
    per = ((1 - alpha) * hard + alpha * kl) * has + kl * alpha * (1 - has)
    return (per if sw is None else per * sw).mean()           # sw: per-photo weight (V7-L); None or ones = V6-KD exactly
