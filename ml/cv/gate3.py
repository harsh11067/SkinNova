"""Skin gate v3 (rules SG1–SG3, docs/decisions.md 2026-11-29): a small network with two outputs on a 256×256 photo
  map   1×16×16 skin logits  (where the skin is)
  image 1 logit              (is this a close photo of skin?)
MobileNetV3-Large: stride-16 + stride-32 features. Training signal
  - human-parsing crops: pixel skin masks → map; image label only when the crop is ≥ 15 % or ≤ 1 % skin
  - skin-condition close-ups: image label 1; map by MIL (the top 30 % of cells must be skin)
  - objects / scenes / materials / textures: image 0, map all 0; 40 % are recoloured to a random skin photo's colours, so colour alone is useless

  python -m ml.cv.gate3 train
  python -m ml.cv.gate3 val       # val only (thresholds, adoption, per-source), test sets unread
  python -m ml.cv.gate3 eval      # thresholds on val (SG1), adoption (SG2), then the test report once (SG3) → reports/v4/skin_gate_v3.json
"""
from __future__ import annotations

import json
import os
import sys

os.environ.setdefault("MALLOC_ARENA_MAX", "2")

import numpy as np
import pandas as pd
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import functional as TF

from ml.common.paths import MODELS, PROCESSED, REPO, REPORTS, SEED, SPLITS, report_meta
from ml.cv.dataset import MEAN, STD, PhoneDegrade, center_square

S, M = 256, 16
CK = MODELS / "cv" / "ckpt" / "gate3.pt"
EPOCHS, PER_EPOCH = 12, 24000


class Gate(nn.Module):
    def __init__(self, pretrained=True):
        super().__init__()
        self.b = timm.create_model("mobilenetv3_large_100.ra_in1k", pretrained=pretrained, features_only=True, out_indices=(3, 4))
        c3, c4 = self.b.feature_info.channels()
        self.l3, self.l4 = nn.Conv2d(c3, 64, 1), nn.Conv2d(c4, 64, 1)
        self.mix = nn.Sequential(nn.Conv2d(64, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU())
        self.map = nn.Conv2d(64, 1, 1)
        self.img = nn.Sequential(nn.Dropout(0.2), nn.Linear(c4 + 64, 1))

    def forward(self, x):
        f3, f4 = self.b(x)
        h = self.mix(self.l3(f3) + F.interpolate(self.l4(f4), size=(M, M), mode="nearest"))
        return self.map(h), self.img(torch.cat([f4.mean((2, 3)), h.mean((2, 3))], 1))


def to_tensor(im):
    return TF.normalize(TF.to_tensor(im), MEAN, STD)


def prep(path):
    """Eval preprocessing (≡ app): centre square → 256 bilinear → normalise."""
    im = Image.open(path if str(path).startswith("/") else REPO / path).convert("RGB")
    return to_tensor(center_square(im).resize((S, S), Image.BILINEAR))


class Ev(Dataset):
    def __init__(self, paths): self.p = list(paths)
    def __len__(self): return len(self.p)
    def __getitem__(self, i): return prep(self.p[i])


class Tr(Dataset):
    def __init__(self, pos, neg, par):
        self.pos, self.neg, self.par, self.deg = pos, neg, par, PhoneDegrade()

    def __len__(self): return PER_EPOCH

    def recolour(self, im, rng):
        ref = np.asarray(Image.open(self.pos[rng.integers(len(self.pos))]).convert("RGB").resize((32, 32)), np.float32).reshape(-1, 3)
        a = np.asarray(im, np.float32); m, s = a.mean((0, 1)), a.std((0, 1)) + 1e-3
        k = rng.uniform(0.6, 1.0)
        out = (a - m) * (1 - k + k * np.clip(ref.std(0) / s, 0.3, 2.0)) + (1 - k) * m + k * ref.mean(0)
        return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8))

    def __getitem__(self, i):
        rng = np.random.default_rng(torch.randint(0, 2 ** 31, (1,)).item())
        kind = rng.choice(3, p=[0.36, 0.42, 0.22]); mask = None
        src = (self.pos, self.neg, self.par)[kind]; it = src[rng.integers(len(src))]
        im = Image.open(it[0] if kind == 2 else it).convert("RGB")
        if kind == 2:
            mask = Image.open(it[1]).convert("L").resize(im.size, Image.NEAREST)
        w, h = im.size
        lo = {0: 0.35, 1: 0.1, 2: 0.06}[kind]; a = rng.uniform(lo, 1.0) ** 0.5; r = np.exp(rng.uniform(-0.25, 0.25))
        cw, ch = int(min(w, max(24, w * a * r))), int(min(h, max(24, h * a / r)))
        x0, y0 = rng.integers(0, w - cw + 1), rng.integers(0, h - ch + 1)
        box = (int(x0), int(y0), int(x0 + cw), int(y0 + ch))
        im = im.crop(box).resize((S, S), Image.BILINEAR)
        if kind == 1 and rng.random() < 0.4:
            im = self.recolour(im, rng)
        mt = np.full((M, M), -1.0, np.float32); y = 1.0 if kind == 0 else 0.0
        if kind == 1:
            mt[:] = 0
        if kind == 2:
            sm = np.asarray(mask.crop(box).resize((S, S), Image.NEAREST), np.float32) / 255
            mt = sm.reshape(M, S // M, M, S // M).mean((1, 3)); fr = sm.mean()
            y = 1.0 if fr >= 0.15 else 0.0 if fr <= 0.01 else -1.0
        if rng.random() < 0.5:
            im = TF.hflip(im); mt = mt[:, ::-1].copy()
        if rng.random() < 0.3:
            im = TF.vflip(im); mt = mt[::-1].copy()
        im = TF.adjust_brightness(im, rng.uniform(0.6, 1.4)); im = TF.adjust_contrast(im, rng.uniform(0.7, 1.3))
        im = TF.adjust_saturation(im, rng.uniform(0.6, 1.4)); im = TF.adjust_hue(im, float(rng.uniform(-0.04, 0.04)))
        return to_tensor(self.deg(im)), torch.from_numpy(mt), torch.tensor([y], dtype=torch.float32), kind


def skin_paths(split: str) -> pd.DataFrame:
    """Skin photos by their disease-model split (train/val/test), all sources incl. DermaCon-IN; faces-and-objects folders excluded."""
    names = {"train": ["train"], "val": ["val", "india_val", "fitz_val"], "test": ["test", "india_test", "fitz_test", "external_bd"]}[split]
    d = pd.concat([pd.read_csv(SPLITS / "v4" / f"{n}.csv", usecols=["img", "source", "tone"]) for n in names])
    d["path"] = [p if p.startswith("/") else str(REPO / p) for p in d.img]
    return d


def index(split):
    d = pd.read_csv(PROCESSED / "gate" / "index.csv", keep_default_na=False)
    return d[d.split == split]


def train():
    torch.manual_seed(SEED); np.random.seed(SEED)
    ix = index("train")
    pos = skin_paths("train")
    pos = pd.concat([pos[pos.source == s].sample(min(3500, (pos.source == s).sum()), random_state=SEED) for s in pos.source.unique()]).path.tolist()
    neg = ix[ix.kind == "neg"].path.tolist(); par = list(ix[ix.kind == "parsing"][["path", "mask"]].itertuples(index=False, name=None))
    print("pos", len(pos), "neg", len(neg), "parsing", len(par), flush=True)
    dl = DataLoader(Tr(pos, neg, par), 64, num_workers=4, multiprocessing_context="forkserver", persistent_workers=True, drop_last=True)
    net = Gate().cuda(); opt = torch.optim.AdamW(net.parameters(), 6e-4, weight_decay=1e-2)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, 6e-4, total_steps=EPOCHS * len(dl), pct_start=0.1); sc = torch.amp.GradScaler()
    iv = index("val"); vs = skin_paths("val").sample(2500, random_state=SEED).path.tolist(); vn = iv[iv.kind == "neg"].sample(2500, random_state=SEED).path.tolist()
    e0, rs = 0, CK.with_name("gate3_resume.pt")                          # restart-safe: full state after every epoch
    if rs.exists():
        z = torch.load(rs, weights_only=False)
        for o, k in ((net, "net"), (opt, "opt"), (sch, "sch"), (sc, "sc")):
            o.load_state_dict(z[k])
        e0 = z["epoch"]; torch.manual_seed(SEED + e0); print("resume after epoch", e0, flush=True)
    for ep in range(e0, EPOCHS):
        net.train(); tot = n = 0
        for x, mt, y, kind in dl:
            x, mt, y, kind = x.cuda(), mt.cuda(), y.cuda(), kind.cuda()
            with torch.autocast("cuda", dtype=torch.float16):
                mp, im = net(x)
            mp, im = mp.float()[:, 0], im.float()
            k = y >= 0
            loss = F.binary_cross_entropy_with_logits(im[k], y[k], pos_weight=torch.tensor(1.0).cuda())
            s = kind != 0
            loss = loss + F.binary_cross_entropy_with_logits(mp[s], mt[s])
            p = kind == 0
            if p.any():
                top = mp[p].flatten(1).topk(int(0.3 * M * M), 1).values
                loss = loss + 0.5 * F.binary_cross_entropy_with_logits(top, torch.ones_like(top))
            opt.zero_grad(); sc.scale(loss).backward(); sc.step(opt); sc.update(); sch.step(); tot += loss.item(); n += 1
        ps, pn = infer(net, vs)[0], infer(net, vn)[0]
        print(json.dumps({"epoch": ep + 1, "loss": round(tot / n, 4), "val_skin_min1pct": float(np.quantile(ps, 0.01)), "val_neg_p99": float(np.quantile(pn, 0.99)),
                          "neg_pass@0.5": float((pn >= .5).mean()), "skin_block@0.5": float((ps < .5).mean())}), flush=True)
        for obj, f in (({"sd": net.state_dict(), "epoch": ep + 1}, CK), ({"net": net.state_dict(), "opt": opt.state_dict(), "sch": sch.state_dict(), "sc": sc.state_dict(), "epoch": ep + 1}, rs)):
            t = f.with_suffix(".tmp"); torch.save(obj, t); os.replace(t, f)
    rs.unlink()
    print("GATE3_TRAINED")


@torch.no_grad()
def infer(net, paths, bs=128):
    net.eval(); P, C = [], []
    for x in DataLoader(Ev(paths), bs, num_workers=3, multiprocessing_context="forkserver"):
        with torch.autocast("cuda", dtype=torch.float16):
            m, i = net(x.cuda())
        P.append(torch.sigmoid(i.float())[:, 0].cpu()); C.append((torch.sigmoid(m.float()) > 0.5).float().mean((1, 2, 3)).cpu())
    return torch.cat(P).numpy(), torch.cat(C).numpy()


def v2_probs(paths):
    from ml.cv.eval_cv import load_model
    from ml.cv.skin_gate import features
    m, _ = load_model(MODELS / "cv" / "ckpt" / "best.pt"); g = np.load(MODELS / "cv" / "skin_gate_v2.npz")
    return 1 / (1 + np.exp(-(features(m, paths) @ g["w"] + float(g["b"])))), float(g["threshold"])


def evaluate(with_test=True):
    net = Gate(False); net.load_state_dict(torch.load(CK, weights_only=False)["sd"]); net.cuda()
    out = {}
    for s in ("val", "test")[:1 + with_test]:
        sk, ng = skin_paths(s), index(s); ng = ng[ng.kind == "neg"]
        out[s] = (sk, infer(net, sk.path)[0], ng, infer(net, ng.path)[0])
        print(s, len(sk), len(ng), flush=True)
        if s == "val":
            sk, ps, ng, pn = out["val"]
            src = sk.source.values
            def ok_block(t): return (ps < t).mean() <= 0.003 and all((ps[src == k] < t).mean() <= 0.005 for k in ("scin", "dermacon_in"))
            grid = np.unique(np.r_[np.geomspace(1e-5, 0.01, 60), np.linspace(0.01, 0.99, 197)])
            tb = max([t for t in grid if ok_block(t)], default=float(grid[0]))
            cand = [t for t in grid if t >= tb and (ps < t).mean() - (ps < tb).mean() <= 0.04]
            good = [t for t in cand if (pn >= t).mean() <= 0.01]
            tp = min(good) if good else max(cand); sg1_ok = bool(good)
            v2n, t2 = v2_probs(ng.path); v2s, _ = v2_probs(sk.path)
            res2 = {"v2_threshold": t2, "v2_nonskin_unconfirmed": float((v2n >= t2).mean()), "v2_skin_warned": float((v2s < t2).mean()),
                    "v3_nonskin_unconfirmed": float((pn >= tp).mean()), "v3_skin_blocked": float((ps < tb).mean())}
            res2["SG2_adopt"] = res2["v3_nonskin_unconfirmed"] <= 0.5 * res2["v2_nonskin_unconfirmed"] and res2["v3_skin_blocked"] <= res2["v2_skin_warned"]
            sg1 = (float(tb), float(tp)); g2 = np.unique(np.r_[grid, np.linspace(0.9, 0.999, 100)])
            phone0 = lambda t: all((ps[src == k] < t).sum() == 0 for k in ("scin", "dermacon_in"))
            tb2 = max([t for t in g2 if (ps < t).mean() <= 0.002 and phone0(t)], default=tb); tp2 = max([t for t in g2 if (ps < t).mean() <= 0.01], default=tp)
            conf2 = float(((ps >= tb2) & (ps < tp2)).mean()); pass2 = float((pn >= tp2).mean()); bl2 = float((ps < tb2).mean())
            ok2 = tb2 <= tp2 and ok_block(tb2) and conf2 <= 0.04 and pass2 <= 0.01 and pass2 <= 0.5 * res2["v2_nonskin_unconfirmed"] and bl2 <= res2["v2_skin_warned"]
            res2["SG1b"] = {"t_block": float(tb2), "t_pass": float(tp2), "skin_blocked": bl2, "skin_confirm": conf2, "nonskin_pass": pass2, "all_limits_hold": bool(ok2)}
            print(tb, tp, res2, flush=True)
            if ok2:
                tb, tp = tb2, tp2
    def table(p, lab):
        return {k: {"n": int((lab == k).sum()), "blocked": float((p[lab == k] < tb).mean()), "confirm": float(((p[lab == k] >= tb) & (p[lab == k] < tp)).mean()),
                    "pass": float((p[lab == k] >= tp).mean())} for k in sorted(set(lab))}
    rep = {**report_meta(), "t_block": float(tb), "t_pass": float(tp), "SG1_preregistered": sg1, "SG1b_used": bool(ok2), "SG1_all_limits_met": sg1_ok, "val_v2_vs_v3": res2}
    for s in out:
        sk, ps, ng, pn = out[s]
        rep[s] = {"skin": table(ps, np.full(len(ps), "all")) | table(ps, sk.source.values.astype(str)), "skin_by_tone": table(ps, sk.tone.fillna("unknown").values.astype(str)),
                  "nonskin": table(pn, np.full(len(pn), "all")) | table(pn, np.array([k if k.startswith(("coco", "places", "imagenette", "dtd_stained", "minc_wood", "minc_leather", "minc_food", "minc_fabric")) else k.split("_")[0] for k in ng.source]))}
    for s in out:                                                        # the pre-registered pair, for transparency
        sk, ps, ng, pn = out[s]
        rep[s]["at_SG1_thresholds"] = {"skin_blocked": float((ps < sg1[0]).mean()), "skin_confirm": float(((ps >= sg1[0]) & (ps < sg1[1])).mean()), "nonskin_pass": float((pn >= sg1[1]).mean())}
    if not with_test:                                                    # val only: look for bugs here, the test sets stay unread
        (REPORTS / "v4" / "skin_gate_v3_val.json").write_text(json.dumps(rep, indent=1)); sk, ps, ng, pn = out["val"]
        pd.concat([sk.assign(kind="skin", p=ps), ng.assign(kind="neg", p=pn)])[["path", "source", "kind", "p"]].to_csv(PROCESSED / "gate" / "val_scores.csv", index=False)
        return print(json.dumps(rep["val"]))
    (REPORTS / "v4").mkdir(exist_ok=True); (REPORTS / "v4" / "skin_gate_v3.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps({k: rep[k] for k in ("t_block", "t_pass", "SG1_all_limits_met", "val_v2_vs_v3")}, indent=1)); print(json.dumps(rep["test"], indent=None)[:2500])


if __name__ == "__main__":
    {"train": train, "val": lambda: evaluate(False), "eval": evaluate}[sys.argv[1]]()
