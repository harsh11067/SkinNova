"""Phone trial of a large teacher (not shipped): DINOv2-B checkpoint -> .tflite, float32 and dynamic-range int8, with parity against PyTorch on validation photos.
.venv-export/bin/python -m ml.cv.export_big --ckpt <best.pt> --out models/big/dinov2b -> reports/v6/big_export.json"""
import argparse, hashlib, json, os, time
from pathlib import Path
import numpy as np
R = Path(__file__).resolve().parents[2]
def main():
    open("/proc/self/oom_score_adj", "w").write("1000")      # if memory runs short this process dies first, never the training
    a = argparse.ArgumentParser(); a.add_argument("--ckpt", required=True); a.add_argument("--out", required=True); a.add_argument("--n", type=int, default=40); a.add_argument("--report", default=str(R / "reports/v6/big_export.json")); a = a.parse_args(); os.nice(15)
    import pandas as pd, timm, torch
    from PIL import Image
    torch.set_num_threads(4); k = torch.load(a.ckpt, map_location="cpu", weights_only=True) if a.ckpt.endswith(".w.pt") else torch.load(a.ckpt, map_location="cpu", weights_only=False)
    m = timm.create_model(k["arch"], pretrained=False, num_classes=len(k["classes"]), img_size=k["size"]); m.load_state_dict({n: v.float() for n, v in k["state_dict"].items()}); m.eval()
    for b in m.modules():
        if hasattr(b, "fused_attn"): b.fused_attn = False      # plain matmul attention: one op set for the phone
    class N(torch.nn.Module):                                   # input NHWC 0..1, like the shipped model
        def __init__(s): super().__init__(); s.m = m; s.register_buffer("mean", torch.tensor(k["mean"]).view(1, 1, 1, 3)); s.register_buffer("std", torch.tensor(k["std"]).view(1, 1, 1, 3))
        def forward(s, x): return s.m(((x - s.mean) / s.std).permute(0, 3, 1, 2)).softmax(-1)
    net = N().eval()
    cj = json.loads((R / "data/splits/v4/classes.json").read_text()); C = json.loads((R / "reports/v4/classes_v4b0.json").read_text())["classes"]
    wrapped = list(k["classes"]) != C
    if list(k["classes"]) != C:                                 # V7-FINAL: a 48-class model sums into the app's 35 classes inside the file
        assert list(k["classes"]) == cj["classes"]; M = torch.zeros(len(cj["classes"]), len(C))
        for i, c in enumerate(cj["classes"]): t = cj["to_champion"][c]; M[i, C.index(t if t in C else "other_skin")] = 1
        class S35(torch.nn.Module):
            def __init__(s): super().__init__(); s.n = net; s.register_buffer("M", M)
            def forward(s, x): return s.n(x) @ s.M
        net = S35().eval(); S = k["size"]; x = torch.rand(1, S, S, 3); import litert_torch
    t0 = time.time(); e = litert_torch.convert(net, (x,)); f32 = Path(a.out + "_f32.tflite"); e.export(str(f32)); print("f32", f32.stat().st_size, round(time.time() - t0), "s", flush=True); del e
    out = {"arch": k["arch"], "size": S, "classes": len(k["classes"]), "ckpt_sha256": hashlib.sha256(Path(a.ckpt).read_bytes()).hexdigest()}
    files = {"f32": f32}
    try:
        from ai_edge_quantizer import quantizer, recipe
        q8 = Path(a.out + "_int8.tflite"); q = quantizer.Quantizer(str(f32)); q.load_quantization_recipe(recipe.dynamic_wi8_afp32())
        if wrapped:   # rules V7-FINAL export correction: the 48 -> 35 sum stays float (an int8 hybrid op rounded the probabilities before adding them)
            from ai_edge_quantizer import qtyping; q.update_quantization_recipe(regex="serving_default_output_0", operation_name=qtyping.TFLOperationName.FULLY_CONNECTED, algorithm_key="no_quantize")
        r = q.quantize(); q8.unlink(missing_ok=True); r.export_model(str(q8)); files["int8"] = q8; print("int8", q8.stat().st_size, flush=True)
    except Exception as ex: out["int8_error"] = repr(ex)[:300]; print(out["int8_error"], flush=True)
    from ml.cv.dataset import center_square
    iv = pd.read_csv(R / "data/splits/v4/india_val.csv", low_memory=False).sample(a.n, random_state=3407); X = []
    for p in iv.img: X.append(np.asarray(center_square(Image.open(R / p).convert("RGB")).resize((S, S), Image.BICUBIC), np.float32)[None] / 255)
    with torch.inference_mode(): ref = np.concatenate([net(torch.from_numpy(v)).numpy() for v in X])
    from ai_edge_litert.interpreter import Interpreter
    for n, f in files.items():
        it = Interpreter(str(f), num_threads=4); it.allocate_tensors(); i, o = it.get_input_details()[0], it.get_output_details()[0]; P = []; t0 = time.time()
        for v in X: it.set_tensor(i["index"], v); it.invoke(); P.append(it.get_tensor(o["index"])[0].copy())
        P = np.stack(P); out[n] = {"bytes": f.stat().st_size, "sha256": hashlib.sha256(f.read_bytes()).hexdigest(), "max_abs_dp": float(np.abs(P - ref).max()), "top1_same": int((P.argmax(1) == ref.argmax(1)).sum()), "top3_set_same": int(sum(set(np.argsort(-p)[:3]) == set(np.argsort(-q)[:3]) for p, q in zip(P, ref))), "n": len(X), "pc_s_per_photo_busy": (time.time() - t0) / len(X)}; print(n, out[n], flush=True); del it
    if wrapped and "int8" in files:   # the summing op must be float: exact sums
        it = Interpreter(str(files["int8"])); last = it._get_ops_details()[-1]; td = {t["index"]: t for t in it.get_tensor_details()}
        out["sum_op"] = {"op": last["op_name"], "weights": td[last["inputs"][1]]["dtype"].__name__}; assert out["sum_op"] == {"op": "FULLY_CONNECTED", "weights": "float32"}, out["sum_op"]
    Path(a.report).write_text(json.dumps(out, indent=1))
if __name__ == "__main__": main()
