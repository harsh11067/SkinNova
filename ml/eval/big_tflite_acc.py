"""Accuracy of the phone files of the large model on india_val (one view, the trainer's own preprocessing), against the PyTorch teacher and v4b0.
.venv-export/bin/python -m ml.eval.big_tflite_acc --file models/big/dinov2b_int8.tflite --name int8 -> reports/v6/big_acc_<name>.json. Validation only."""
import argparse, hashlib, json, os, time
from pathlib import Path
import numpy as np, pandas as pd
R = Path(__file__).resolve().parents[2]
def main():
    open("/proc/self/oom_score_adj", "w").write("1000"); os.nice(19); a = argparse.ArgumentParser(); a.add_argument("--file", required=True); a.add_argument("--name", required=True); a.add_argument("--threads", type=int, default=3); a = a.parse_args()
    from PIL import Image
    from torchvision import transforms as T
    from ml.cv.train_v4 import tf_eval
    from ai_edge_litert.interpreter import Interpreter
    c = json.loads((R / "data/splits/v4_run1/classes.json").read_text()); cl = c["classes"]; gs = sorted(set(c["group"].values())); G = np.array([[c["group"][x] == g for g in gs] for x in cl], float); iv = pd.read_csv(R / "data/splits/v4_run1/india_val.csv", low_memory=False); y = np.array([cl.index(x) for x in iv.cls])
    it = Interpreter(str(a.file), num_threads=a.threads); it.allocate_tensors(); i, o = it.get_input_details()[0], it.get_output_details()[0]; S = int(i["shape"][1]); tf = tf_eval(S, (0, 0, 0), (1, 1, 1)); P = []; t0 = time.time()
    for n, p in enumerate(iv.img):
        it.set_tensor(i["index"], tf(Image.open(R / p).convert("RGB")).permute(1, 2, 0).numpy()[None].astype(np.float32)); it.invoke(); P.append(it.get_tensor(o["index"])[0].copy())
        if n % 200 == 199: print(n + 1, round(time.time() - t0), "s", flush=True)
    P = np.stack(P); b = pd.read_csv(R / "data/processed/v5/preds/v4b0/india_val.csv", low_memory=False).set_index("img").loc[iv.img]; case = pd.factorize(b.case_id)[0]; B = b[[f"p_{x}" for x in cl]].values; z = np.load(Path.home() / "skinnova-data/kaggle_out/v4_dinov2b/teacher_logits_t_dinov2b.npz"); L = z["L_india_val"].astype(np.float64); assert list(z["img_india_val"]) == list(iv.img); Q = np.exp(L - L.max(1, keepdims=True)); Q /= Q.sum(1, keepdims=True)
    h = lambda q, k: (np.argsort(-q, 1)[:, :k] == y[:, None]).any(1).astype(float); f = lambda q: ((q @ G).argmax(1) == G[y].argmax(1)).astype(float)
    rng = np.random.default_rng(3407); ids = [np.where(case == k)[0] for k in range(case.max() + 1)]
    def ci(v): s = [v[np.concatenate([ids[k] for k in rng.integers(0, len(ids), len(ids))])].mean() for _ in range(2000)]; return {"value": float(v.mean()), "ci95": [float(np.percentile(s, 2.5)), float(np.percentile(s, 97.5))]}
    out = {"file": a.name, "sha256": hashlib.sha256(Path(a.file).read_bytes()).hexdigest(), "views": 1, "n": len(y), "tflite": {"top1": float(h(P, 1).mean()), "top3": float(h(P, 3).mean()), "family": float(f(P).mean())}, "pytorch_two_views": {"top1": float(h(Q, 1).mean()), "top3": float(h(Q, 3).mean()), "family": float(f(Q).mean())}, "v4b0_four_views": {"top1": float(h(B, 1).mean()), "top3": float(h(B, 3).mean()), "family": float(f(B).mean())},
           "minus_v4b0": {f"top{k}": ci(h(P, k) - h(B, k)) for k in (1, 3)} | {"family": ci(f(P) - f(B))}, "minus_pytorch_top3": ci(h(P, 3) - h(Q, 3))}
    (R / f"reports/v6/big_acc_{a.name}.json").write_text(json.dumps(out, indent=1)); print("DONE", json.dumps(out), flush=True)
if __name__ == "__main__": main()
