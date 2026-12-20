"""What the app needs to run the large pair (DINOv2-B int8 + MONET int8, one view each) and what that changes, from the phone files' own predictions (validation only).
CUDA_VISIBLE_DEVICES= .venv/bin/python -m ml.eval.big_app [--fixtures]  -> android assets cv/big.json, reports/v6/big_app.json; --fixtures (in .venv-export) -> androidTest cv_fixtures/expected_big.json
Safety guard: P(suspicious) used by the rules is the larger of the app model's and the pair's whenever only the app model reaches the rule's 0.15, so the pair can add a cancer alert but never remove one."""
import argparse, hashlib, json
from pathlib import Path
import numpy as np
R = Path(__file__).resolve().parents[2]; D = Path.home() / "skinnova-data"; ALL = {"dinov2b": (R / "models/big/dinov2b_int8.tflite", 448), "monet": (D / "kaggle_out/v6_big/big_monet_int8.tflite", 336),
       "dinov2b48": (R / "models/big/dinov2b48_int8.tflite", 448), "medsiglip": (R / "models/big/medsiglip48_int8.tflite", 448)}   # V7-FINAL members (MedSigLIP: private file)
FILES = {m: ALL[m] for m in ("dinov2b", "monet")}; SEEN = {"scin", "pad_ufes20"}; SUS, FLAG = "suspicious_lesion", 0.15
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()


def temper(P, T): L = np.log(np.clip(np.asarray(P, np.float64), 1e-12, 1)) / T; L -= L.max(-1, keepdims=True); e = np.exp(L); return e / e.sum(-1, keepdims=True)


def guard(pair, app):
    """P(suspicious) for the rules: never below the flag when the app model alone flags."""
    return np.where((app >= FLAG) & (pair < FLAG), app, pair)


def build(ladder=None, report=None, spec_out=None):
    """V6 pair by default; with --ladder reports/v7/<name>_ladder.json any judged pack (members, temperatures and file hashes from that ladder)."""
    import pandas as pd
    from ml.eval import scorecard as sc
    global FILES
    lad = json.loads(Path(ladder or R / "reports/v6/big_ladder.json").read_text()); T, want = lad["temperature"], lad["files_sha256"]
    v6 = "candidates" in lad; FILES = {m: ALL[m] for m in (("dinov2b", "monet") if v6 else lad["members"])}; res = lad["candidates"]["both"] if v6 else lad; med = "medsiglip" in FILES; cc = json.loads((R / "reports/v4/classes_v4b0.json").read_text()); C = cc["classes"]; pre = json.loads((R / "android/app/src/main/assets/cv/preprocess.json").read_text()); assert pre["classes"] == C
    for m, (f, _) in FILES.items(): assert sha(f) == want[m], f"{m}: not the judged file"
    P, S = {}, {}
    for s in ("india_val", "val"):
        z = {m: np.load(D / f"data/processed/v6/big/{m}_{s}.npz", allow_pickle=False) for m in FILES}; assert all(str(z[m]["sha256"]) == want[m] for m in z); m0 = next(iter(z)); im = [str(x) for x in z[m0]["img"]]; assert all([str(x) for x in z[m]["img"]] == im for m in z)
        d = pd.read_csv(R / f"data/processed/v5/preds/v4b0/{s}.csv", low_memory=False).drop_duplicates("img").set_index("img").loc[im].reset_index(); P[s] = sum(temper(z[m]["P"], T[m]) for m in z) / len(z); S[s] = d
    n = S["india_val"][["img", "case_id", "y", "tone", "source"]].copy(); n[[f"p_{c}" for c in C]] = P["india_val"]; sel = sc.score(sc.load(n, cc), do_select=True); k = next(v for v in sel.values() if isinstance(v, dict) and "t_leaf" in v)
    i = C.index(SUS); keep = ~S["val"].source.isin(SEEN).values if med else np.ones(len(S["val"]), bool)   # MedSigLIP saw SCIN / PAD-UFES-20 (V6-MED)
    y = (S["val"].y == SUS).values[keep]; app = S["val"][f"p_{SUS}"].values[keep]; pair = P["val"][keep, i]; g = guard(pair, app); f = lambda x, m: float((x[m] >= FLAG).mean())
    rep = {"pair_is_the_judged_one": True, **({} if v6 else {"members": list(FILES), "ladder": str(Path(ladder).resolve().relative_to(R.resolve())), "scin_pad_left_out": med}),
           "ladder_adopted": res["replace_champion"], "ladder_items": res["items"], "selective": k,
           "suspicious_val": {"n": int(y.sum()), "recall": {"app": f(app, y), "pair": f(pair, y), "pair_with_guard": f(g, y)}, "flagged_others": {"app": f(app, ~y), "pair": f(pair, ~y), "pair_with_guard": f(g, ~y)}, "newly_missed_with_guard": int(((app >= FLAG) & (g < FLAG) & y).sum())}}
    Path(spec_out or R / "android/app/src/main/assets/cv/big.json").write_text(json.dumps({"version": 1, "classes": C, "t_leaf": k["t_leaf"], "t_group": k["t_group"], "models": [{"file": f"big_{m}_int8.tflite", "size": s, "bytes": f.stat().st_size, "sha256": sha(f), "temperature": T[m]} for m, (f, s) in FILES.items()]}, indent=1))
    Path(report or R / "reports/v6/big_app.json").write_text(json.dumps(rep, indent=1)); print(json.dumps(rep, indent=1))


def finish(spec, device=None, tag="v0.4.1", repo="harsh11067/SkinNova"):
    """Adds what the app shows and needs to an asset spec, keeping every judged number: each file's download link (a GitHub release asset; the app only
    opens it in the browser) and, from a phone run (scripts/device_tests.sh -> reports/device/<run>/big_time.json), the median seconds per photo and the
    memory the set needs above the app: measured peak minus before, plus 20 %, in whole 100 MB (V7: 1,466 MB -> 1,800)."""
    import math
    p = Path(spec); j = json.loads(p.read_text())
    for m in j["models"]: m["url"] = f"https://github.com/{repo}/releases/download/{tag}/{m['file']}"
    if device:
        t = json.loads((Path(device) / "big_time.json").read_text()); assert t["n"] >= 20, "fewer than 20 phone runs"
        j["extra_mb"] = int(t["peak_mb"] - t["before_mb"]); j["need_mb"] = int(math.ceil(j["extra_mb"] * 1.2 / 100) * 100); j["secs"] = int(round(t["median_s"])); j["device_run"] = str(Path(device))
    p.write_text(json.dumps(j, indent=1)); print({k: v for k, v in j.items() if k != "classes"})


def fixtures(spec=None):
    from PIL import Image
    from ai_edge_litert.interpreter import Interpreter
    from ml.cv.dataset import center_square
    M = json.loads(Path(spec or R / "android/app/src/main/assets/cv/big.json").read_text()); e = R / "android/app/src/androidTest/assets/cv_fixtures"; out = []
    imgs = [x["file"] for x in json.loads((e / "expected.json").read_text())]; acc = {f: np.zeros(len(M["classes"])) for f in imgs}
    for spec in M["models"]:
        m = spec["file"].removeprefix("big_").removesuffix("_int8.tflite"); f, S = ALL[m]; assert sha(f) == spec["sha256"], f"{m}: not the file in big.json"; it = Interpreter(str(f), num_threads=4); it.allocate_tensors(); a, b = it.get_input_details()[0], it.get_output_details()[0]
        for n in imgs: x = np.asarray(center_square(Image.open(e / n).convert("RGB")).resize((S, S), Image.BILINEAR), np.float32)[None] / 255; it.set_tensor(a["index"], x); it.invoke(); acc[n] += temper(it.get_tensor(b["index"])[0], spec["temperature"]) / len(M["models"])
    (e / "expected_big.json").write_text(json.dumps([{"file": n, "leaf": dict(zip(M["classes"], map(float, acc[n])))} for n in imgs])); print("fixtures", len(imgs))


if __name__ == "__main__":
    a = argparse.ArgumentParser(); a.add_argument("--fixtures", action="store_true"); a.add_argument("--ladder", default=None); a.add_argument("--report", default=None); a.add_argument("--spec-out", default=None); a.add_argument("--finish", default=None, help="asset spec to add links and phone numbers to"); a.add_argument("--device", default=None); a.add_argument("--spec", default=None); a = a.parse_args()
    finish(a.finish, a.device) if a.finish else fixtures(a.spec) if a.fixtures else build(a.ladder, a.report, a.spec_out)
