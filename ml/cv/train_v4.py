"""v4 image model (data_v4.md §3 T1–T5, T8). Same script for the teacher (Kaggle) and the phone students (local RTX 3050).

  loss = soft-CE(leaf) + 0.3 · CE(group)  [ (1-α)·that + α·KL(teacher ‖ student, T=2) with --kd ]
  sampler: ≥ 40 % phone/clinic photos, sqrt-class-balanced inside each half, Fitzpatrick V–VI ×1.5
  weights: EMA (0.9995) of the last epoch — no epoch is picked on val, so val stays honest

  python -m ml.cv.train_v4 --arch efficientnet_b0.ra_in1k --size 384 --tag _v4b0 [--kd models/cv/teacher_logits_X.npz[,…_Y.npz]] (+ unlabelled photos, V6-KD) [--resume]
"""
from __future__ import annotations

import argparse
import json
import os
import time

os.environ.setdefault("MALLOC_ARENA_MAX", "2")

import numpy as np
import pandas as pd
import timm
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import transforms as T

from ml.common.paths import MODELS, REPO, REPORTS, SPLITS, report_meta
from ml.cv.dataset import MEAN, STD, PhoneDegrade, center_square

OUT = SPLITS / "v4"


def spec(od=OUT):
    c = json.loads((od / "classes.json").read_text())
    classes = c["classes"]; groups = sorted(set(c["group"].values()))
    G = torch.zeros(len(classes), len(groups))
    for i, k in enumerate(classes):
        G[i, groups.index(c["group"][k])] = 1
    return c, classes, groups, G


def tf_train(size, mean=MEAN, std=STD):
    return T.Compose([T.RandomResizedCrop(size, scale=(0.35, 1.0), ratio=(0.75, 1.33)), T.RandomHorizontalFlip(), T.RandomVerticalFlip(),
                      T.RandomApply([T.RandomRotation(25)], p=0.5), T.ColorJitter(0.35, 0.3, 0.2, 0.03), PhoneDegrade(), T.ToTensor(), T.Normalize(mean, std)])


def tf_eval(size, mean=MEAN, std=STD):
    return T.Compose([T.Lambda(center_square), T.Resize((size, size), interpolation=T.InterpolationMode.BILINEAR), T.ToTensor(), T.Normalize(mean, std)])


class DS(Dataset):
    def __init__(self, df, classes, tf, kd=None, sw=None):
        self.p = [p if p.startswith("/") else str(REPO / p) for p in df.img]
        ix = {c: i for i, c in enumerate(classes)}
        self.y = np.zeros((len(df), len(classes)), np.float32)
        for r, s in enumerate(df.soft):
            for k, v in json.loads(s).items():
                self.y[r, ix[k]] += v
        self.tf, self.kd = tf, kd
        self.sw = np.ones(len(df), np.float32) if sw is None else np.asarray(sw, np.float32)      # per-photo loss weight (V7-L)

    def __len__(self): return len(self.p)

    def __getitem__(self, i):
        im = self.tf(Image.open(self.p[i]).convert("RGB"))
        return im, self.y[i], (self.kd[i] if self.kd is not None else np.zeros(1, np.float32)), self.sw[i]


def weights(df):
    n = df.cls.value_counts()
    w = (1 / np.sqrt(df.cls.map(n))).values * np.where(df.tone == "fitz_5_6", 1.5, 1.0)
    ph = df.phone_photo.values.astype(bool)
    share = w[ph].sum() / w.sum()
    if share < 0.4:
        w[ph] *= (0.4 / 0.6) * w[~ph].sum() / w[ph].sum()
    return w, float(w[ph].sum() / w.sum())


@torch.no_grad()
def logits(model, df, size, bs=48, mean=MEAN, std=STD, views=("id",)):
    """Mean over views of log-softmax-free logits (views: id, h, v, r180). In-process loader: 7.8 GB box."""
    model.eval(); tf = tf_eval(size, mean, std); L = []
    paths = [p if p.startswith("/") else str(REPO / p) for p in df.img]
    for s in range(0, len(paths), bs):
        x = torch.stack([tf(Image.open(p).convert("RGB")) for p in paths[s:s + bs]]).cuda()
        o = 0
        for v in views:
            xv = x if v == "id" else x.flip(-1) if v == "h" else x.flip(-2) if v == "v" else x.flip(-1, -2)
            with torch.autocast("cuda", dtype=torch.float16):
                o = o + model(xv).float()
        L.append((o / len(views)).cpu())
    return torch.cat(L)


def quick(L, df, classes, groups, G):
    P = L.softmax(1); y = torch.tensor([classes.index(c) for c in df.cls]); gy = G[y].argmax(1)
    t = P.topk(3, 1).indices
    return {"top1": float((t[:, 0] == y).float().mean()), "top3": float((t == y[:, None]).any(1).float().mean()), "group_top1": float(((P @ G).argmax(1) == gy).float().mean())}


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--arch", default="efficientnet_b0.ra_in1k"); a.add_argument("--size", type=int, default=384); a.add_argument("--epochs", type=int, default=20)
    a.add_argument("--bs", type=int, default=32); a.add_argument("--lr", type=float, default=4e-4); a.add_argument("--wd", type=float, default=2e-2)
    a.add_argument("--layer-decay", type=float, default=1.0); a.add_argument("--drop", type=float, default=0.3); a.add_argument("--workers", type=int, default=4)
    a.add_argument("--per-epoch", type=int, default=0); a.add_argument("--kd", default=""); a.add_argument("--alpha", type=float, default=0.7); a.add_argument("--tag", required=True)
    a.add_argument("--seed", type=int, default=3407); a.add_argument("--mix", type=float, default=0.0); a.add_argument("--drop-path", type=float, default=0.0); a.add_argument("--init", default=""); a.add_argument("--limit", type=int, default=0); a.add_argument("--ckpt-blocks", action="store_true"); a.add_argument("--resume", action="store_true")
    a.add_argument("--split", default="v4", help="folder under data/splits with classes.json, train/unlabelled/india_val/val.csv")
    a.add_argument("--sus-weight", type=float, default=1.0, help="loss multiplier for photos whose hard label is suspicious_lesion (V7-L)")
    a.add_argument("--backbone", default="", help="start from these backbone weights instead of the published ones (V7-SSL: ssl_backbone_e*.pt)"); a = a.parse_args()
    torch.manual_seed(a.seed); np.random.seed(a.seed); torch.backends.cudnn.benchmark = True
    od = SPLITS / a.split; c, classes, groups, G = spec(od); G = G.cuda()
    tr = pd.read_csv(od / "train.csv", low_memory=False); iv = pd.read_csv(od / "india_val.csv", low_memory=False); va = pd.read_csv(od / "val.csv", low_memory=False)
    if a.limit: tr, iv, va = (d.sample(min(a.limit, len(d)), random_state=0).reset_index(drop=True) for d in (tr, iv, va))       # smoke test only
    kd = None
    if a.kd:
        from ml.cv.kd import loss as kd_loss, targets
        kf = a.kd.split(","); kd = targets(kf, classes, list(tr.img), "train")
    w, ph = weights(tr)
    sw = np.where(tr.cls.values == "suspicious_lesion", a.sus_weight, 1.0)
    if a.kd:
        un = pd.read_csv(od / "unlabelled.csv", low_memory=False); un = un.head(a.limit) if a.limit else un
        kd = np.concatenate([kd, targets(kf, classes, list(un.img), "unlabelled")]); w = np.concatenate([w, np.full(len(un), np.median(w))]); sw = np.concatenate([sw, np.ones(len(un))]); tr = pd.concat([tr, un[["img"]].assign(soft="{}")], ignore_index=True)
    n = a.per_epoch or len(tr)
    if a.arch == "medsiglip":
        from ml.cv.medsiglip_timm import MEAN as m0, STD as s0, build as build_med
        model = build_med(len(classes), a.size, a.drop, a.drop_path).cuda(); mean, std = m0, s0
    elif a.arch == "monet":
        from ml.cv.monet_timm import build
        model = build(len(classes), a.size, a.drop).cuda(); mean, std = (0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)
    else:
        model = timm.create_model(a.arch, pretrained=True, num_classes=len(classes), drop_rate=a.drop, **({"drop_path_rate": a.drop_path} if a.drop_path else {}), **({"img_size": a.size} if "vit" in a.arch or "eva" in a.arch else {})).cuda()
        cfg = timm.data.resolve_data_config({}, model=model); mean, std = cfg["mean"], cfg["std"]
    if a.backbone:
        from timm.models.vision_transformer import checkpoint_filter_fn
        kb = torch.load(a.backbone, map_location="cpu", weights_only=False); assert kb["arch"] == a.arch, (kb["arch"], a.arch)
        r = model.load_state_dict(checkpoint_filter_fn({k: v.float() for k, v in kb["state_dict"].items()}, model), strict=False)
        assert not r.unexpected_keys and set(r.missing_keys) <= {"head.weight", "head.bias"}, r; print("backbone from", a.backbone, "epoch", kb.get("epoch"), flush=True)
    if a.ckpt_blocks: model.set_grad_checkpointing(True)
    if a.init:
        k0 = torch.load(MODELS / "cv" / "ckpt" / f"best{a.init}.pt", map_location="cpu", weights_only=False); assert k0["classes"] == classes and k0["arch"] == a.arch and k0["size"] == a.size; model.load_state_dict(k0["state_dict"]); print("initialised from", a.init, flush=True)
    ds = DS(tr, classes, tf_train(a.size, mean, std), kd, sw)
    dl = DataLoader(ds, a.bs, sampler=WeightedRandomSampler(w, n, replacement=True), num_workers=a.workers, multiprocessing_context="forkserver", persistent_workers=True,
                    drop_last=True, pin_memory=True, prefetch_factor=2)
    from timm.optim import param_groups_layer_decay
    from timm.utils import ModelEmaV3
    params = param_groups_layer_decay(model, a.wd, layer_decay=a.layer_decay) if a.layer_decay < 1 else timm.optim.param_groups_weight_decay(model, a.wd)
    opt = torch.optim.AdamW(params, lr=a.lr)
    total = a.epochs * len(dl); warm = max(1, len(dl) // 2)
    base = [g.get("lr_scale", 1.0) * a.lr for g in opt.param_groups]
    lr = lambda s: min(1, s / warm) * (0.01 + 0.99 * 0.5 * (1 + np.cos(np.pi * min(1, s / total))))
    sc = torch.amp.GradScaler(); ema = ModelEmaV3(model, decay=0.9995, use_warmup=True)
    d = MODELS / "cv" / "ckpt"; d.mkdir(parents=True, exist_ok=True); last = d / f"last{a.tag}.pt"; hist, start, step, t0 = [], 0, 0, time.time()
    if a.resume and last.exists():
        k = torch.load(last, map_location="cuda", weights_only=False)
        model.load_state_dict(k["m"]); ema.module.load_state_dict(k["e"]); opt.load_state_dict(k["o"]); sc.load_state_dict(k["s"]); hist, start, step = k["h"], k["ep"], k["step"]
        torch.manual_seed(a.seed + 1000 * start); np.random.seed(a.seed + start)      # a resumed run must not replay epoch 1's sampling order
        print("resumed", start, flush=True)
    print(json.dumps({"train": len(tr), "per_epoch": n, "phone_share_sampled": round(ph, 3), "classes": len(classes), "groups": len(groups)}), flush=True)
    for ep in range(start, a.epochs):
        model.train(); tot = cnt = 0
        for x, y, tl, wt in dl:
            f = lr(step)
            for g, b in zip(opt.param_groups, base):
                g["lr"] = b * f
            x, y, tl, wt = x.cuda(non_blocking=True), y.cuda(non_blocking=True), tl.cuda(non_blocking=True), wt.cuda(non_blocking=True).float()
            y0_ = y; y = 0.95 * y + 0.05 / y.shape[1]
            if a.mix > 0 and kd is None and np.random.rand() < a.mix:            # CutMix / MixUp, half each: the target is mixed by the true area / weight
                pm = torch.randperm(len(x), device=x.device)
                if np.random.rand() < 0.5:
                    lam = float(np.random.beta(1.0, 1.0)); H, W = x.shape[-2:]; rh, rw = int(H * (1 - lam) ** .5), int(W * (1 - lam) ** .5); cy, cx = np.random.randint(H), np.random.randint(W)
                    y0, y1, x0, x1 = max(cy - rh // 2, 0), min(cy + rh // 2, H), max(cx - rw // 2, 0), min(cx + rw // 2, W); x[:, :, y0:y1, x0:x1] = x[pm][:, :, y0:y1, x0:x1]; lam = 1 - (y1 - y0) * (x1 - x0) / (H * W)
                else:
                    lam = float(np.random.beta(0.2, 0.2)); x = lam * x + (1 - lam) * x[pm]
                y = lam * y + (1 - lam) * y[pm]; wt = lam * wt + (1 - lam) * wt[pm]
            with torch.autocast("cuda", dtype=torch.float16):
                o = model(x)
            o = o.float(); lp = o.log_softmax(1)
            hard = ((-(y * lp).sum(1) + 0.3 * -((y @ G) * torch.log((lp.exp() @ G).clamp_min(1e-7))).sum(1)) * wt).mean()
            loss = hard if kd is None else kd_loss(o, y0_, tl, G, a.alpha, sw=wt)
            opt.zero_grad(set_to_none=True); sc.scale(loss).backward(); sc.unscale_(opt); nn.utils.clip_grad_norm_(model.parameters(), 2.0); sc.step(opt); sc.update()
            step += 1; ema.update(model, step=step); tot += loss.item(); cnt += 1
        Gc = G.cpu(); m = ema.module
        hist.append({"epoch": ep + 1, "loss": round(tot / cnt, 4), "india_val": quick(logits(m, iv, a.size, mean=mean, std=std), iv, classes, groups, Gc),
                     "val": quick(logits(m, va, a.size, mean=mean, std=std), va, classes, groups, Gc), "min": round((time.time() - t0) / 60, 1)})
        print(json.dumps(hist[-1]), flush=True)
        tmp = last.with_suffix(".tmp"); torch.save({"m": model.state_dict(), "e": m.state_dict(), "o": opt.state_dict(), "s": sc.state_dict(), "h": hist, "ep": ep + 1, "step": step}, tmp); tmp.replace(last)
    torch.save({"arch": a.arch, "size": a.size, "mean": mean, "std": std, "classes": classes, "state_dict": ema.module.state_dict(), "args": vars(a)}, d / f"best{a.tag}.pt")
    (REPORTS / "v4").mkdir(exist_ok=True); (REPORTS / "v4" / f"train{a.tag}.json").write_text(json.dumps({**report_meta(), "args": vars(a), "phone_share_sampled": ph, "history": hist}, indent=1))
    print("TRAIN_DONE", a.tag, flush=True)


if __name__ == "__main__":
    main()
