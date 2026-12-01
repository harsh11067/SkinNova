"""DDI once for the large pair with the safety guard (rules ND-ddi, V6-BIG-own). Evaluation only, local, scores kept outside the repository; the report holds rates only.
1) .venv-export/bin/python -m ml.eval.ddi_big predict   2) .venv/bin/python -m ml.eval.ddi_big report -> reports/v6/ddi_big.json"""
import json, os, sys
from pathlib import Path
import numpy as np
R = Path(__file__).resolve().parents[2]; S = Path.home() / "skinnova-data/data/processed/v6/ddi_pair.npz"; OUT = R / "reports/v6/ddi_big.json"
def predict():
    if S.exists(): raise SystemExit("predictions exist: DDI is scored once")
    from PIL import Image
    from ai_edge_litert.interpreter import Interpreter
    from ml.cv.train_v4 import tf_eval
    from ml.eval.big_app import FILES, temper
    from ml.eval.ddi import load
    M = json.loads((R / "android/app/src/main/assets/cv/big.json").read_text()); d = load(); P = 0
    for m, (f, size) in FILES.items():
        part = S.with_name(f"ddi_part_{m}.npz"); T = next(x["temperature"] for x in M["models"] if x["file"] == f"big_{m}_int8.tflite")
        if part.exists(): P = P + temper(np.load(part, allow_pickle=False)["q"], T) / len(FILES); continue
        it = Interpreter(str(f), num_threads=4); it.allocate_tensors(); i, o = it.get_input_details()[0], it.get_output_details()[0]; tf = tf_eval(size, (0, 0, 0), (1, 1, 1)); q = []
        for n, p in enumerate(d.path): it.set_tensor(i["index"], tf(Image.open(p).convert("RGB")).permute(1, 2, 0).numpy()[None].astype(np.float32)); it.invoke(); q.append(it.get_tensor(o["index"])[0].copy()); n % 200 == 199 and print(m, n + 1, flush=True)
        np.savez(part, q=np.stack(q)); P = P + temper(np.stack(q), T) / len(FILES)
    np.savez(S, P=P, classes=np.array(M["classes"], dtype=str), names=np.array([os.path.basename(x) for x in d.path], dtype=str)); print("PRED_DONE", P.shape)
def report():
    if OUT.exists(): raise SystemExit("ddi_big.json exists: DDI is scored once per candidate")
    from ml.common.paths import REPORTS, report_meta
    from ml.cv.compare_v4 import V, load_v4
    from ml.cv.train_v4 import logits
    from ml.eval.big_app import guard
    from ml.eval.ddi import N_EXPECTED, P_FLAG, load, report as rep
    d = load(); z = np.load(S, allow_pickle=False); assert [os.path.basename(x) for x in d.path] == z["names"].tolist(); cl = z["classes"].tolist(); m, k = load_v4("_v4b0"); T = json.loads((REPORTS / "v4/compare_v4b0.json").read_text())["temperature"]; a = (logits(m, d.assign(img=d.path), k["size"], mean=k["mean"], std=k["std"], views=V) / T).softmax(1).numpy()[:, k["classes"].index("suspicious_lesion")].astype(float)
    old = json.loads((REPORTS / "v5/ddi_v4b0.json").read_text()); assert abs(float((a[d.malignant.values] >= P_FLAG).mean()) - old["all"]["flagged_malignant"]) < 0.01, "app model does not reproduce its own DDI report"
    p = z["P"][:, cl.index("suspicious_lesion")]; g = guard(p, a); OUT.write_text(json.dumps({**report_meta(), "rule": "ND-ddi, V6-BIG-own", "images": len(d), "complete_set": len(d) == N_EXPECTED, "threshold": P_FLAG, **rep(d, g), "pair_without_guard": rep(d, p)}, indent=1)); r = json.loads(OUT.read_text()); print({t: {x: (round(v, 3) if isinstance(v, float) else v) for x, v in r[t].items()} for t in ("all", "tone_I-II", "tone_III-IV", "tone_V-VI")}); print("without guard", {x: r["pair_without_guard"]["all"][x] for x in ("flagged_malignant", "flagged_benign", "auroc")})
if __name__ == "__main__": {"predict": predict, "report": report}[sys.argv[1]]()
