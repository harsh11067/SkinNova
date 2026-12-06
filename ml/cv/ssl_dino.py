"""V7-SSL: DINO + iBOT + KoLeo continued pre-training of the DINOv2-B backbone on our own skin photos (docs/rules.md V7-SSL). Labels are never read.

  torchrun --nproc_per_node 2 -m ml.cv.ssl_dino --csv data/splits/v4/train.csv,data/splits/v4/unlabelled.csv --out models/cv/ssl  [--epochs 25] [--limit N]
Writes <out>/last.pt (resume), <out>/ssl_backbone_e<k>.pt (EMA teacher backbone, fp16, timm keys) and <out>/log.jsonl.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import time

import numpy as np
import pandas as pd
import timm
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageFilter
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T

from ml.common.paths import REPO

ARCH = "vit_base_patch14_reg4_dinov2.lvd142m"
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


class Blur:
    def __init__(self, p): self.p = p
    def __call__(self, im): return im.filter(ImageFilter.GaussianBlur(random.uniform(0.1, 2.0))) if random.random() < self.p else im


class MultiCrop(Dataset):
    """2 global crops (224) + 8 local crops (98); colour augmentation kept mild (V7-SSL)."""
    def __init__(self, paths, n_local=8):
        self.p = paths; self.n_local = n_local
        col = [T.RandomHorizontalFlip(), T.RandomVerticalFlip(), T.RandomApply([T.ColorJitter(0.2, 0.2, 0.1, 0.02)], p=0.8), T.RandomGrayscale(0.05)]
        nm = [T.ToTensor(), T.Normalize(MEAN, STD)]
        self.g1 = T.Compose([T.RandomResizedCrop(224, scale=(0.32, 1.0), interpolation=T.InterpolationMode.BICUBIC), *col, Blur(1.0), *nm])
        self.g2 = T.Compose([T.RandomResizedCrop(224, scale=(0.32, 1.0), interpolation=T.InterpolationMode.BICUBIC), *col, Blur(0.1), *nm])
        self.lc = T.Compose([T.RandomResizedCrop(98, scale=(0.05, 0.32), interpolation=T.InterpolationMode.BICUBIC), *col, Blur(0.5), *nm])

    def __len__(self): return len(self.p)

    def __getitem__(self, i):
        im = Image.open(self.p[i]).convert("RGB")
        return torch.stack([self.g1(im), self.g2(im)]), torch.stack([self.lc(im) for _ in range(self.n_local)])


class Head(nn.Module):
    """MLP → 256 bottleneck → cosine against K normalised prototypes (weight-normed last layer with g = 1)."""
    def __init__(self, d=768, hidden=2048, bottleneck=256, k=16384):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(d, hidden), nn.GELU(), nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, bottleneck))
        self.proto = nn.Parameter(torch.randn(k, bottleneck) * 0.02)

    def forward(self, x): return F.normalize(self.mlp(x), dim=-1) @ F.normalize(self.proto, dim=-1).t()


class Net(nn.Module):
    def __init__(self, pretrained=True, drop_path=0.0):
        super().__init__()
        self.bb = timm.create_model(ARCH, pretrained=pretrained, num_classes=0, dynamic_img_size=True, drop_path_rate=drop_path)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, 1, self.bb.embed_dim))
        self.dino, self.ibot = Head(self.bb.embed_dim), Head(self.bb.embed_dim)

    def tokens(self, x, mask=None):
        """All tokens after the final norm. mask: (B, h, w) bool, masked patches replaced by the mask token before the position embedding (iBOT)."""
        b = self.bb; x = b.patch_embed(x)                                  # NHWC with dynamic_img_size
        if mask is not None:
            x = torch.where(mask[..., None], self.mask_token.to(x.dtype), x)
        x = b.norm_pre(b.patch_drop(b._pos_embed(x)))
        x = timm.models._manipulate.checkpoint_seq(b.blocks, x) if b.grad_checkpointing and self.training else b.blocks(x)
        return b.norm(x)


def block_mask(B, h, w, rng):
    """Half of the images get 10-50 % of their patches masked in random rectangles (iBOT block masking); the rest none."""
    m = np.zeros((B, h, w), bool)
    for i in range(B):
        if rng.random() < 0.5: continue
        target = int(rng.uniform(0.1, 0.5) * h * w); tries = 0
        while m[i].sum() < target and tries < 50:
            area = rng.uniform(4, max(5, target - m[i].sum())); ar = math.exp(rng.uniform(math.log(0.3), math.log(1 / 0.3)))
            bh, bw = min(h, max(1, int(round(math.sqrt(area * ar))))), min(w, max(1, int(round(math.sqrt(area / ar)))))
            y, x = rng.integers(0, h - bh + 1), rng.integers(0, w - bw + 1); m[i, y:y + bh, x:x + bw] = True; tries += 1
    return torch.from_numpy(m)


def koleo(x, eps=1e-8):
    """KoLeo as in DINOv2: nearest neighbour found without gradient, then -log of the distance to it."""
    x = F.normalize(x.float(), dim=-1)
    with torch.no_grad():
        dots = x @ x.t(); dots.fill_diagonal_(-2.0); nn_ = dots.argmax(1)
    return -torch.log(F.pairwise_distance(x, x[nn_], eps=eps) + eps).mean()


def cosine(a, b, t, T_):
    return b + (a - b) * 0.5 * (1 + math.cos(math.pi * min(1.0, t / max(1, T_))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True); ap.add_argument("--out", required=True); ap.add_argument("--epochs", type=int, default=25); ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--workers", type=int, default=2); ap.add_argument("--limit", type=int, default=0); ap.add_argument("--k", type=int, default=16384); ap.add_argument("--no-pretrained", action="store_true")
    ap.add_argument("--max-steps", type=int, default=0, help="smoke test only")
    ap.add_argument("--budget-min", type=float, default=0, help="stop after the epoch that would pass this many minutes (a Kaggle session has 12 h)"); a = ap.parse_args()
    ddp = "RANK" in os.environ
    if ddp: dist.init_process_group("nccl"); rank, world = dist.get_rank(), dist.get_world_size()
    else: rank, world = 0, 1
    torch.cuda.set_device(rank % torch.cuda.device_count()); dev = torch.device("cuda"); torch.manual_seed(3407 + rank); random.seed(3407 + rank); rng = np.random.default_rng(3407 + rank)
    paths = []
    for f in a.csv.split(","):
        d = pd.read_csv(f, usecols=["img"], low_memory=False); paths += [p if p.startswith("/") else str(REPO / p) for p in d.img]
    paths = sorted(set(paths)); paths = paths[:a.limit] if a.limit else paths
    os.makedirs(a.out, exist_ok=True); lastf = os.path.join(a.out, "last.pt")

    student, teacher = Net(not a.no_pretrained, 0.1).to(dev), Net(not a.no_pretrained, 0.0).to(dev)
    teacher.load_state_dict(student.state_dict()); [p.requires_grad_(False) for p in teacher.parameters()]; teacher.eval()
    student.bb.set_grad_checkpointing(True)
    from timm.optim import param_groups_layer_decay
    bb_groups = param_groups_layer_decay(student.bb, 0.04, layer_decay=0.9)
    for g in bb_groups: g["base_lr"] = 2e-5 * g.get("lr_scale", 1.0); g["kind"] = "bb"
    head_p = [*student.dino.mlp.parameters(), *student.ibot.mlp.parameters()]; proto = [student.dino.proto, student.ibot.proto]
    groups = bb_groups + [{"params": head_p, "base_lr": 5e-4, "weight_decay": 0.04, "kind": "head"}, {"params": proto, "base_lr": 5e-4, "weight_decay": 0.04, "kind": "proto"},
                          {"params": [student.mask_token], "base_lr": 5e-4, "weight_decay": 0.0, "kind": "head"}]
    opt = torch.optim.AdamW(groups, lr=0.0); sc = torch.amp.GradScaler()
    model = nn.parallel.DistributedDataParallel(student, find_unused_parameters=True) if ddp else student
    c_dino = torch.zeros(1, a.k, device=dev); c_ibot = torch.zeros(1, a.k, device=dev); start, step = 0, 0
    if os.path.exists(lastf):
        k = torch.load(lastf, map_location="cpu", weights_only=False)
        student.load_state_dict(k["student"]); teacher.load_state_dict(k["teacher"]); opt.load_state_dict(k["opt"]); sc.load_state_dict(k["sc"])
        c_dino, c_ibot, start, step = k["c_dino"].to(dev), k["c_ibot"].to(dev), k["epoch"], k["step"]
        if rank == 0: print("resumed after epoch", start, flush=True)
    ds = MultiCrop(paths); per_rank = len(ds) // world; steps_ep = per_rank // a.bs; total = a.epochs * steps_ep
    if rank == 0: print(json.dumps({"photos": len(ds), "world": world, "steps_per_epoch": steps_ep, "epochs": a.epochs, "start": start}), flush=True)
    t0 = time.time(); ep = start - 1
    for ep in range(start, a.epochs):
        order = np.random.default_rng(3407 + ep).permutation(len(ds))[rank::world][:steps_ep * a.bs]
        dl = DataLoader(torch.utils.data.Subset(ds, order.tolist()), a.bs, shuffle=False, num_workers=a.workers, drop_last=True, pin_memory=True, persistent_workers=False, prefetch_factor=4)
        warm = ep == 0                                                              # epoch 1: head MLPs only (backbone + prototypes frozen)
        for p in student.bb.parameters(): p.requires_grad_(not warm)
        for p in proto: p.requires_grad_(not warm)
        tt = 0.04 + (0.07 - 0.04) * min(1.0, ep / 5); model.train(); agg = {"dino": 0.0, "ibot": 0.0, "koleo": 0.0, "n": 0}
        for gl, lo in dl:
            if a.max_steps and agg["n"] >= a.max_steps: break
            B = gl.shape[0]; gl = gl.to(dev, non_blocking=True).transpose(0, 1).flatten(0, 1); lo = lo.to(dev, non_blocking=True).transpose(0, 1).flatten(0, 1)   # crop-major: (2B,...), (8B,...)
            wd = 0.04 + (0.2 - 0.04) * 0.5 * (1 - math.cos(math.pi * min(1.0, step / max(1, total))))
            for g in opt.param_groups:
                if g["kind"] == "bb": f = cosine(1.0, 0.0, max(0, step - steps_ep), max(1, total - steps_ep)) * min(1.0, max(0, step - steps_ep) / max(1, steps_ep // 2))
                else: f = min(1.0, step / max(1, steps_ep // 4)) * (0.5 * (1 + math.cos(math.pi * min(1.0, step / total))))
                g["lr"] = g["base_lr"] * f; g["weight_decay"] = wd if g["weight_decay"] > 0 else 0.0
            h = w = 224 // 14; mask = block_mask(2 * B, h, w, rng).to(dev)
            mi = mask.flatten(1); img_of = mi.nonzero()[:, 0]                                            # masked patches only (memory: K = 16,384)
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
                tz = teacher.tokens(gl); n0 = teacher.bb.num_prefix_tokens
                td = teacher.dino(tz[:, 0]).float(); ti = teacher.ibot(tz[:, n0:][mi]).float()            # (2B,K), (M,K)
                pd_ = F.softmax((td - c_dino) / tt, -1); pi_ = F.softmax((ti - c_ibot) / tt, -1)
            with torch.autocast("cuda", dtype=torch.float16):
                m = model.module if ddp else model
                sg = m.tokens(gl, mask); sl = m.tokens(lo)
                sd_g = m.dino(sg[:, 0]).float(); sd_l = m.dino(sl[:, 0]).float(); si = m.ibot(sg[:, n0:][mi]).float()
            ls_g = F.log_softmax(sd_g / 0.1, -1).view(2, B, -1); ls_l = F.log_softmax(sd_l / 0.1, -1).view(-1, B, ls_g.shape[-1]); tq = pd_.view(2, B, -1)
            terms = [-(tq[i] * ls_g[j]).sum(-1).mean() for i in range(2) for j in range(2) if i != j] + [-(tq[i] * ls_l[j]).sum(-1).mean() for i in range(2) for j in range(ls_l.shape[0])]
            l_dino = sum(terms) / len(terms)
            per = -(pi_ * F.log_softmax(si / 0.1, -1)).sum(-1); cnt = mi.sum(1).float(); nimg = int((cnt > 0).sum())      # per masked patch; each image weighs 1
            l_ibot = (per / cnt[img_of]).sum() / max(1, nimg) if len(per) else sd_g.sum() * 0
            l_ko = koleo(sg[:B, 0]); loss = l_dino + l_ibot + 0.1 * l_ko
            opt.zero_grad(set_to_none=True); sc.scale(loss).backward(); sc.unscale_(opt); nn.utils.clip_grad_norm_(student.parameters(), 3.0); sc.step(opt); sc.update()
            with torch.no_grad():
                mom = 1 - (1 - 0.994) * 0.5 * (1 + math.cos(math.pi * min(1.0, step / total)))
                for ps, pt in zip(student.parameters(), teacher.parameters()): pt.mul_(mom).add_(ps.detach(), alpha=1 - mom)
                bd = td.mean(0, keepdim=True); bi = ti.mean(0, keepdim=True) if len(ti) else c_ibot.clone()
                if ddp: dist.all_reduce(bd); dist.all_reduce(bi); bd /= world; bi /= world
                c_dino = 0.9 * c_dino + 0.1 * bd; c_ibot = 0.9 * c_ibot + 0.1 * bi
            step += 1; agg["n"] += 1
            for k_, v in (("dino", l_dino), ("ibot", l_ibot), ("koleo", l_ko)): agg[k_] += float(v)
            if not math.isfinite(float(loss)): raise SystemExit("non-finite loss")
            if rank == 0 and agg["n"] % 200 == 0: print(f"ep {ep + 1} step {agg['n']}/{steps_ep} dino {agg['dino'] / agg['n']:.3f} ibot {agg['ibot'] / agg['n']:.3f} koleo {agg['koleo'] / agg['n']:.3f} {(time.time() - t0) / 60:.0f} min", flush=True)
        if rank == 0:
            rec = {"epoch": ep + 1, **{k_: round(agg[k_] / max(1, agg["n"]), 4) for k_ in ("dino", "ibot", "koleo")}, "steps": agg["n"], "teacher_temp": tt, "min": round((time.time() - t0) / 60, 1)}
            open(os.path.join(a.out, "log.jsonl"), "a").write(json.dumps(rec) + "\n"); print(json.dumps(rec), flush=True)
            sd = {k_: v.half() for k_, v in teacher.bb.state_dict().items()}; torch.save({"arch": ARCH, "epoch": ep + 1, "state_dict": sd}, os.path.join(a.out, f"ssl_backbone_e{ep + 1}.pt"))
            prev = os.path.join(a.out, f"ssl_backbone_e{ep}.pt"); os.path.exists(prev) and os.remove(prev)
            tmp = lastf + ".tmp"; torch.save({"student": student.state_dict(), "teacher": teacher.state_dict(), "opt": opt.state_dict(), "sc": sc.state_dict(), "c_dino": c_dino.cpu(), "c_ibot": c_ibot.cpu(), "epoch": ep + 1, "step": step}, tmp); os.replace(tmp, lastf)
        if ddp: dist.barrier()
        per_ep = (time.time() - t0) / 60 / (ep + 1 - start)
        if a.budget_min and (time.time() - t0) / 60 + per_ep > a.budget_min:
            if rank == 0: print(f"BUDGET_STOP after epoch {ep + 1} ({per_ep:.0f} min per epoch); resume from last.pt", flush=True)
            break
    if rank == 0 and ep + 1 >= a.epochs: print("SSL_DONE", flush=True)
    if ddp: dist.destroy_process_group()


if __name__ == "__main__":
    main()
