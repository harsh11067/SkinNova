"""Export skin gate v3 → LiteRT (CLAUDE.md rule 10: no artifact without its parity report). Run in .venv-export:
  .venv-export/bin/python -m ml.cv.export_gate
Refuses to ship unless reports/v4/skin_gate_v3.json says SG2 adopted. C3: |Δp| ≤ 0.01 and the same verdict on 200 skin + 200 non-skin images."""
import hashlib
import json
import shutil

import numpy as np
import pandas as pd
import torch
from PIL import Image

from ml.common.paths import ANDROID_ASSETS, MODELS, PROCESSED, REPO, REPORTS, SPLITS, report_meta
from ml.cv.dataset import MEAN, STD, center_square
from ml.cv.gate3 import CK, M, S, Gate


class NHWC(torch.nn.Module):
    def __init__(self, m): super().__init__(); self.m = m
    def forward(self, x):
        a, b = self.m(x.permute(0, 3, 1, 2)); return a.reshape(1, M * M), b


def pre(p):
    im = center_square(Image.open(p if str(p).startswith("/") else REPO / p).convert("RGB")).resize((S, S), Image.BILINEAR)
    return ((np.asarray(im, np.float32) / 255 - np.array(MEAN, np.float32)) / np.array(STD, np.float32))[None]


def main():
    import litert_torch
    from ai_edge_litert.interpreter import Interpreter
    rep0 = json.loads((REPORTS / "v4" / "skin_gate_v3.json").read_text()); assert rep0["val_v2_vs_v3"]["SG2_adopt"], "SG2 not met: gate v3 is not adopted"
    net = Gate(False); net.load_state_dict(torch.load(CK, map_location="cpu", weights_only=False)["sd"]); w = NHWC(net.eval()).eval()
    iv = pd.read_csv(SPLITS / "v4" / "india_val.csv").sample(200, random_state=1).img.tolist()
    ng = pd.read_csv(PROCESSED / "gate" / "index.csv", keep_default_na=False); ng = ng[(ng.kind == "neg") & (ng.split == "val")].sample(200, random_state=1).path.tolist()
    out = MODELS / "tflite" / "skin_gate.tflite"; litert_torch.convert(w, (torch.from_numpy(pre(iv[0])),)).export(str(out))
    it = Interpreter(model_path=str(out)); it.allocate_tensors(); inp = it.get_input_details()[0]["index"]; od = it.get_output_details()
    i_img = next(o["index"] for o in od if np.prod(o["shape"]) == 1); i_map = next(o["index"] for o in od if np.prod(o["shape"]) > 1)
    tb, tp = rep0["t_block"], rep0["t_pass"]; V = lambda p: 0 if p < tb else 1 if p < tp else 2; sig = lambda x: 1 / (1 + np.exp(-x)); md = mm = 0.0; same = 0; fx = []
    for p in iv + ng:
        x = pre(p)
        with torch.no_grad(): a, b = w(torch.from_numpy(x))
        it.set_tensor(inp, x); it.invoke(); q, m = float(sig(it.get_tensor(i_img).ravel()[0])), sig(it.get_tensor(i_map).ravel())
        d = abs(float(torch.sigmoid(b)) - q); md = max(md, d); mm = max(mm, float(np.abs(torch.sigmoid(a).numpy().ravel() - m).max())); same += V(float(torch.sigmoid(b))) == V(q); fx.append((p, q, float((m > .5).mean())))
    sha = hashlib.sha256(out.read_bytes()).hexdigest()
    rep = {**report_meta(model_sha=sha[:16]), "n": 400, "max_abs_dp": md, "max_abs_dmap": mm, "same_verdict": same / 400, "bytes": out.stat().st_size, "C3_pass": md <= 0.01 and mm <= 0.02 and same == 400}
    (REPORTS / "v4" / "gate_parity.json").write_text(json.dumps(rep, indent=1)); print(rep); assert rep["C3_pass"]
    shutil.copyfile(out, ANDROID_ASSETS / "cv" / "skin_gate.tflite")
    (ANDROID_ASSETS / "cv" / "skin_gate.json").write_text(json.dumps({"size": S, "map": M, "mean": list(MEAN), "std": list(STD), "t_block": tb, "t_pass": tp, "model_sha256": sha}, indent=1))
    d = REPO / "android/app/src/androidTest/assets/gate_fixtures"; shutil.rmtree(d, ignore_errors=True); d.mkdir(parents=True); ex = []
    for k, (p, q, c) in enumerate(fx[:10] + fx[200:210]):          # redistributable? DermaCon photos stay out of the repo: .gitignore lists this folder
        Image.open(p if str(p).startswith("/") else REPO / p).convert("RGB").save(d / f"{k:02d}.png"); ex.append({"file": f"{k:02d}.png", "p": q, "coverage": c})
    (d / "expected.json").write_text(json.dumps(ex, indent=1))


if __name__ == "__main__":
    main()
