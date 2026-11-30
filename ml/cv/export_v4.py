"""Export an adopted v4 student (CV2 / ladder passed) → assets/cv/skin_cls.tflite + preprocess.json (rule 10: parity report or it does not ship). Run in .venv-export:
  .venv-export/bin/python -m ml.cv.export_v4 --tag _v4b0
Old-key scores, leaves and 4-view logit averaging are produced here exactly as CvClassifier.kt + V4View.kt do; C3 compares PyTorch and LiteRT on 200 val images."""
import argparse
import hashlib
import json
import shutil

import numpy as np
import pandas as pd
import timm
import torch
from PIL import Image

from ml.common.paths import ANDROID_ASSETS, FIXTURES, LABELS, MODELS, REPO, REPORTS, SPLITS, report_meta
from ml.common.v4_view import check_map, old_scores
from ml.cv.dataset import center_square

F = {"id": lambda x: x, "h": lambda x: x[:, :, ::-1], "v": lambda x: x[:, ::-1], "r180": lambda x: x[:, ::-1, ::-1]}


class NHWC(torch.nn.Module):
    """(leaf logits[, concept logits]): the concept head (ml/cv/concept_head.py) is linear on the same pooled features, so it cannot change the leaf answers."""
    def __init__(self, m, h=None):
        super().__init__(); self.m, self.h = m, None
        if h is not None:
            self.h = torch.nn.Linear(h["W"].shape[1], h["W"].shape[0])
            with torch.no_grad(): self.h.weight.copy_(torch.from_numpy(h["W"].astype(np.float32))); self.h.bias.copy_(torch.from_numpy(h["b"].astype(np.float32)))
    def forward(self, x):
        x = x.permute(0, 3, 1, 2)
        if self.h is None: return self.m(x)
        p = self.m.forward_head(self.m.forward_features(x), pre_logits=True); return self.m.get_classifier()(p), self.h(p)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--tag", required=True); ap.add_argument("--parity-only", action="store_true", help="C3 check before the ladder decides; nothing is shipped"); args = ap.parse_args(); tag = args.tag
    import litert_torch
    from ai_edge_litert.interpreter import Interpreter
    cf = REPORTS / "v4" / f"compare{tag}.json"; cmp = json.loads(cf.read_text()) if cf.exists() else {"rule": {}, "temperature": json.loads((REPORTS / "v5" / f"ladder{tag}.json").read_text())["temperature"]}; lad = REPORTS / "v5" / f"ladder{tag}.json"
    assert args.parity_only or cmp["rule"].get("CV2_adopt") or (lad.exists() and json.loads(lad.read_text())["replace_champion"]), "neither CV2 nor the ladder adopted this model"
    k = torch.load(MODELS / "cv" / "ckpt" / f"best{tag}.pt", map_location="cpu", weights_only=False); cl, S = k["classes"], k["size"]; cfz = REPORTS / "v4" / f"classes{tag}.json"; c = json.loads((cfz if cfz.exists() else SPLITS / "v4" / "classes.json").read_text()); assert cl == c["classes"]; hp = MODELS / "cv" / f"concept_head{tag}.npz"; H = np.load(hp) if hp.exists() and len(np.load(hp)["names"]) else None
    keys = [x["key"] for x in json.loads(LABELS.read_text())["classes"]]; check_map(c["old"], cl, keys); T = cmp["temperature"]; sel = json.loads((REPORTS / "v5" / f"scorecard{tag}_india_val.json").read_text())["selective"]
    m = timm.create_model(k["arch"], pretrained=False, num_classes=len(cl)); m.load_state_dict(k["state_dict"]); w = NHWC(m.eval(), H).eval(); mean, std = (np.array(k[n], np.float32) for n in ("mean", "std"))
    def pre(p): return ((np.asarray(center_square(Image.open(REPO / p).convert("RGB")).resize((S, S), Image.BILINEAR), np.float32) / 255 - mean) / std)[None]
    va = pd.read_csv(SPLITS / "v4" / "val.csv", low_memory=False).sample(140, random_state=3407); iv = pd.read_csv(SPLITS / "v4" / "india_val.csv", low_memory=False).sample(60, random_state=3407); imgs = va.img.tolist() + iv.img.tolist()
    out = MODELS / "tflite" / f"skin_cls{tag}.tflite"; litert_torch.convert(w, (torch.from_numpy(pre(imgs[0])),)).export(str(out))
    it = Interpreter(model_path=str(out)); it.allocate_tensors(); i0 = it.get_input_details()[0]["index"]; od = it.get_output_details(); assert len(od) == (1 if H is None else 2); o0 = next(o["index"] for o in od if o["shape"][-1] == len(cl)); o1 = next((o["index"] for o in od if o["shape"][-1] != len(cl)), None); assert H is None or len(H["names"]) not in (1, len(cl))
    def pt(x):
        with torch.no_grad(): r = w(torch.from_numpy(np.ascontiguousarray(x))); return (r if H is None else r[0])[0].numpy().astype(np.float64)
    def con(x, f):
        if f == "pt":
            with torch.no_grad(): return np.mean([w(torch.from_numpy(np.ascontiguousarray(v(x))))[1][0].numpy() for v in F.values()], 0)
        o = []
        for v in F.values(): it.set_tensor(i0, np.ascontiguousarray(v(x))); it.invoke(); o.append(it.get_tensor(o1)[0].copy())
        return np.mean(o, 0)
    def tf(x): it.set_tensor(i0, np.ascontiguousarray(x)); it.invoke(); return it.get_tensor(o0)[0].astype(np.float64)
    def probs(f, x): z = np.mean([f(v(x)) for v in F.values()], 0) / T; e = np.exp(z - z.max()); return e / e.sum()
    md = mo = mc = 0.0; same = same_old = csame = 0
    for p in imgs:
        x = pre(p); a, b = probs(pt, x), probs(tf, x); md = max(md, float(np.abs(a - b).max())); same += a.argmax() == b.argmax(); oa, ob = (np.array([s["p"] for s in old_scores(dict(zip(cl, map(float, q))), c["old"], keys)]) for q in (a, b)); mo = max(mo, float(np.abs(oa - ob).max())); same_old += oa.argmax() == ob.argmax()
        if H is not None: ca, cb = con(x, "pt"), con(x, "tf"); mc = max(mc, float(np.abs(ca - cb).max())); csame += bool(((ca >= H["thresholds"]) == (cb >= H["thresholds"])).all())
    sha = hashlib.sha256(out.read_bytes()).hexdigest(); rep = {**report_meta(model_sha=sha[:16]), "tag": tag, "n": len(imgs), "views": list(F), "max_abs_dprob_leaf": md, "max_abs_dprob_old": mo, "top1_agreement_leaf": same / len(imgs), "top1_agreement_old": same_old / len(imgs), "bytes": out.stat().st_size, "tflite_sha256": sha, "concepts": [] if H is None else [str(n) for n in H["names"]], "max_abs_dconcept_logit": mc, "concept_chips_identical": None if H is None else csame / len(imgs)}
    rep["C3_pass"] = bool(md <= 0.01 and mo <= 0.01 and same / len(imgs) >= .995 and same_old / len(imgs) >= .995 and mc <= .02 and (H is None or csame / len(imgs) >= .99)); (REPORTS / "v5" / f"cv_parity{tag}.json").write_text(json.dumps(rep, indent=1)); print(json.dumps(rep)); assert rep["C3_pass"]
    if args.parity_only: return
    A = ANDROID_ASSETS / "cv"; shutil.copyfile(out, A / "skin_cls.tflite")
    (A / "preprocess.json").write_text(json.dumps({"size": S, "mean": mean.tolist(), "std": std.tolist(), "temperature": T, "classes": cl, "layout": "NHWC", "normalize_long_side": 512, "model_sha256": sha, "dataset_rev": "v4", "arch": k["arch"], "tta": list(F), "tta_mode": "logits",
                                                    "old": c["old"], "groups": c["group"], "t_leaf": sel["t_leaf"], "t_group": sel["t_group"], "concepts": [] if H is None else [{"name": str(n), "t": float(t)} for n, t in zip(H["names"], H["thresholds"])]}, indent=1))
    mf = ANDROID_ASSETS / "model_manifest.json"; j = json.loads(mf.read_text()); j["cv"].update({"file": "cv/skin_cls.tflite", "input": [1, S, S, 3], "temperature": T, "sha256": sha, "classes": cl}); mf.write_text(json.dumps(j, indent=2) + "\n")
    d = FIXTURES / "v4_select_cases.json"; r = np.random.default_rng(3407); cs = []             # shared Python ≡ Kotlin cases for softmax + old view + selective answer
    for s in (1, 3, 6, 9, 12):
        for _ in range(8):
            z = r.normal(0, s, len(cl)); q = np.exp((z - z.max()) / T); q /= q.sum(); cs.append({"logits": z.tolist(), "p": q.tolist(), **decide(dict(zip(cl, q)), c["group"], sel["t_leaf"], sel["t_group"])})
    for tl, tg in ((None, None), (None, .5), (.5, None)): cs.append({"logits": z.tolist(), "p": q.tolist(), "t_leaf": tl, "t_group": tg, "override": True, **decide(dict(zip(cl, q)), c["group"], tl, tg)})
    d.write_text(json.dumps({"T": T, "classes": cl, "groups": c["group"], "t_leaf": sel["t_leaf"], "t_group": sel["t_group"], "cases": cs}))
    e = REPO / "android/app/src/androidTest/assets/cv_fixtures"; ex = []                        # same 20 pictures as before; only the expected numbers change
    for f in sorted(e.glob("*.png")):
        im = Image.open(f).convert("RGB"); x = ((np.asarray(center_square(im).resize((S, S), Image.BILINEAR), np.float32) / 255 - mean) / std)[None]; ex.append({"file": f.name, "probs": {s["key"]: s["p"] for s in old_scores(dict(zip(cl, map(float, probs(tf, x)))), c["old"], keys)}, "tta": list(F)})
    (e / "expected.json").write_text(json.dumps(ex, indent=1)); print("shipped", sha[:12], "t_leaf", sel["t_leaf"], "t_group", sel["t_group"], {x["kind"]: sum(y["kind"] == x["kind"] for y in cs) for x in cs})


def decide(p, group, tl, tg):
    top = sorted(p, key=lambda k: -p[k])
    if tl is not None and p[top[0]] >= tl: return {"kind": "LEAF", "keys": top[:3]}
    g: dict = {}
    for k, v in p.items(): g[group[k]] = g.get(group[k], 0.0) + v
    b = max(g, key=g.get); return {"kind": "GROUP", "keys": [b]} if tg is not None and g[b] >= tg else {"kind": "UNSURE", "keys": []}


if __name__ == "__main__":
    main()
