"""V6-BIG: the whole V5-L ladder and V5-lesion on the phone files' OWN predictions (int8, one view). Validation sets only; india_test is never read.
  predict (restart-safe, low priority):  .venv-export/bin/python -m ml.eval.big_judge predict --model dinov2b --file <int8.tflite> --sets india_val,isic_val,fitz_val,val
  import:  .venv/bin/python -m ml.eval.big_judge import-kaggle --model monet --npz <probs.npz> --file <int8.tflite> --report <big_monet.json>
  judge:  CUDA_VISIBLE_DEVICES= .venv/bin/python -m ml.eval.big_judge judge [--fixtures-under-triage N] [--device <report.json>]  -> reports/v6/big_ladder.json
Predictions: <data>/processed/v6/big/<model>_<set>.npz (img, P, sha256 of the model file). An item that was not measured is None, and None never passes."""
import argparse, hashlib, io, json, os, pickle, time, zipfile
from pathlib import Path

import numpy as np

R = Path(__file__).resolve().parents[2]; D = Path(os.environ.get("SKINNOVA_DATA", Path.home() / "skinnova-data")); OUT = D / "data/processed/v6/big"
SETS = ("india_val", "val", "fitz_val", "isic_val"); MODELS = ["dinov2b", "monet", "dinov2b48", "medsiglip"]; SEEN = {"scin", "pad_ufes20"}; P90_S, PEAK_MB = 14.0, 1228.8; MIN_FREE_MB = 1500


def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def blend(ps):
    """Equal weights over models; every model must have the same photos in the same order."""
    imgs = [i for i, _ in ps]
    if any(list(x) != list(imgs[0]) for x in imgs): raise ValueError("models were not run on the same photos in the same order")
    return imgs[0], sum(p for _, p in ps) / len(ps)


def temper(P, T):
    """Temperature on saved probabilities: softmax(log p / T). The log of a softmax differs from the logits by a constant per row, so this equals tempering the logits."""
    L = np.log(np.clip(P.astype(np.float64), 1e-12, 1)) / T; L -= L.max(1, keepdims=True); e = np.exp(L); return e / e.sum(1, keepdims=True)


def fit_T(P, y):
    """Same grid and criterion as compare_v4.fit_T."""
    y = np.asarray(y); return float(min(np.geomspace(0.4, 3.0, 80), key=lambda t: -np.log(np.clip(temper(P, t)[np.arange(len(y)), y], 1e-12, 1)).mean()))


def device_ok(d):
    """None when nothing was measured (or too little of it); otherwise p90 <= 14 s and peak <= 1.2 GB on the test phone."""
    if not d or d.get("p90_s") is None or d.get("peak_mb") is None or d.get("n", 0) < 20: return None
    return bool(d["p90_s"] <= P90_S and d["peak_mb"] <= PEAK_MB)


def final(items, lesion_ok): return bool(lesion_ok is True and items and all(v is True for v in items.values()))


def busy(args=None, free_mb=None):
    """True when a training runs or memory is low: the predictor then saves, leaves with code 75, and the queue waits."""
    if args is None:
        args = []
        for q in Path("/proc").glob("[0-9]*/cmdline"):
            try: args.append(q.read_bytes().replace(b"\0", b" ").decode(errors="replace"))
            except OSError: pass
    if free_mb is None: free_mb = int(next(l for l in open("/proc/meminfo") if l.startswith("MemAvailable")).split()[1]) // 1024
    return free_mb < MIN_FREE_MB or any("python" in x.split(" ")[0] and " -m ml.cv." in x for x in args)


def predict(a):
    try: open("/proc/self/oom_score_adj", "w").write("1000")      # if memory runs short this process dies first, never the training
    except OSError: pass
    os.nice(19)
    import pandas as pd
    from PIL import Image
    from ai_edge_litert.interpreter import Interpreter
    from ml.cv.train_v4 import tf_eval
    h = sha(a.file); it = Interpreter(str(a.file), num_threads=a.threads); it.allocate_tensors(); i, o = it.get_input_details()[0], it.get_output_details()[0]; tf = tf_eval(int(i["shape"][1]), (0, 0, 0), (1, 1, 1)); OUT.mkdir(parents=True, exist_ok=True)
    for s in a.sets.split(","):
        assert s in SETS, f"{s}: only validation sets"
        imgs = pd.read_csv(D / f"data/splits/v4/{s}.csv", usecols=["img"]).img.astype(str).tolist(); f = OUT / f"{a.model}_{s}.npz"; P = []
        if f.exists():
            z = np.load(f, allow_pickle=False); assert str(z["sha256"]) == h and list(z["img"]) == imgs[:len(z["P"])], f"{f} belongs to another model file or photo list"; P = list(z["P"])
        t0, n0 = time.time(), len(P)
        def save():
            t = f.with_suffix(".tmp.npz"); np.savez(t, img=np.array(imgs[:len(P)], dtype=str), P=np.stack(P).astype(np.float32), sha256=np.array(h)); t.replace(f)
        for j in range(n0, len(imgs)):
            p = imgs[j]; x = tf(Image.open(p if p.startswith("/") else D / p).convert("RGB")).permute(1, 2, 0).numpy()[None].astype(np.float32); it.set_tensor(i["index"], x); it.invoke(); P.append(it.get_tensor(o["index"])[0].copy())
            if j % 20 == 19 and busy(): save(); print("PAUSED", a.model, s, j + 1, flush=True); raise SystemExit(75)
            if j % 100 == 99: save(); print(a.model, s, j + 1, "/", len(imgs), round((time.time() - t0) / (j + 1 - n0), 2), "s/photo", flush=True)
        if len(P) > n0: save()
        print("SET_DONE", a.model, s, len(P), flush=True)


class _Names(pickle.Unpickler):
    """Only numpy's own array rebuild: a file that asks for anything else is refused, so nothing in it can run."""
    OK = {("numpy.core.multiarray", "_reconstruct"), ("numpy._core.multiarray", "_reconstruct"), ("numpy", "ndarray"), ("numpy", "dtype")}

    def find_class(s, m, n):
        if (m, n) not in s.OK: raise pickle.UnpicklingError(f"refused {m}.{n}")
        return super().find_class(m, n)


def read_names(z, key):
    f = io.BytesIO(z.read(key + ".npy")); F = np.lib.format; v = F.read_magic(f); _, _, dt = (F.read_array_header_1_0 if v == (1, 0) else F.read_array_header_2_0)(f)
    return [str(x) for x in (_Names(f).load() if dt == object else F.read_array(io.BytesIO(z.read(key + ".npy")), allow_pickle=False)).reshape(-1)]


def import_kaggle(a):
    """Kaggle predictions -> the same per-set files; the photo names must equal the split's, in order, and the model file must be the one in the kernel's report."""
    import pandas as pd
    z = zipfile.ZipFile(a.npz); h = sha(a.file); want = json.loads(Path(a.report).read_text())["int8_sha256"]; q = np.load(a.npz, allow_pickle=False); OUT.mkdir(parents=True, exist_ok=True)
    if h != want: raise ValueError("model file differs from the kernel's report")
    for s in (a.sets.split(",") if getattr(a, "sets", "") else SETS):
        if f"P_{s}" not in q.files: print("NOT IN FILE", s); continue
        im = read_names(z, f"img_{s}"); f = OUT / f"{a.model}_{s}.npz"
        if im != pd.read_csv(D / f"data/splits/v4/{s}.csv", usecols=["img"]).img.astype(str).tolist(): raise ValueError(f"{s}: other photos or another order")
        if f.exists(): raise ValueError(f"{f} exists: not overwritten")
        np.savez(f, img=np.array(im, dtype=str), P=q[f"P_{s}"], sha256=np.array(h)); print("IMPORTED", s, len(im))


def load_model(m, sets=SETS):
    import pandas as pd
    out, hs = {}, set()
    for s in sets:
        f = OUT / f"{m}_{s}.npz"; z = np.load(f, allow_pickle=False); imgs = pd.read_csv(D / f"data/splits/v4/{s}.csv", usecols=["img"]).img.astype(str).tolist()
        if list(z["img"]) != imgs: raise ValueError(f"{f}: {len(z['img'])} of {len(imgs)} photos, not complete or another list")
        out[s] = (imgs, z["P"].astype(np.float64)); hs.add(str(z["sha256"]))
    if len(hs) != 1: raise ValueError(f"{m}: sets come from different model files")
    return out, hs.pop()


def judge(a):
    try: open("/proc/self/oom_score_adj", "w").write("1000")
    except OSError: pass
    import pandas as pd
    from ml.cv.ladder_v5 import lesion
    from ml.eval import scorecard as sc
    cc = json.loads((R / "reports/v4/classes_v4b0.json").read_text()); C = cc["classes"]; pc = [f"p_{c}" for c in C]; dev = json.loads(Path(a.device).read_text()) if a.device else {}
    champ = {s: pd.read_csv(D / f"data/processed/v5/preds/v4b0/{s}.csv", low_memory=False).drop_duplicates("img").set_index("img") for s in SETS}
    raw, shas, T, missing = {}, {}, {}, {}
    for m in ("dinov2b", "monet"):
        try: raw[m], shas[m] = load_model(m)
        except (FileNotFoundError, ValueError) as e: missing[m] = str(e); continue
        assert raw[m]["val"][1].shape[1] == len(C); im, p = raw[m]["val"]; T[m] = fit_T(p, [C.index(x) for x in champ["val"].loc[im].y]); raw[m] = {s: (i, temper(q, T[m])) for s, (i, q) in raw[m].items()}
    cand = {k: {s: blend([raw[m][s] for m in ms]) for s in SETS} for k, ms in {"dinov2b": ["dinov2b"], "both": ["dinov2b", "monet"]}.items() if all(m in raw for m in ms)}; out = {"missing": missing, "temperature": T, "files_sha256": shas, "views": 1, "champion": "v4b0", "candidates": {}}
    for k, q in cand.items():
        old, new = {}, {}
        for s in ("india_val", "val", "fitz_val"):
            im, p = q[s]; o = champ[s].loc[im].reset_index(); n = o[["img", "case_id", "y", "tone", "source"]].copy(); n[pc] = p; old[s], new[s] = sc.load(o, cc), sc.load(n, cc)
            if s == "val": w = (o.source == "scin").values; old["scin_val"], new["scin_val"] = sc.load(o[w].reset_index(drop=True), cc), sc.load(n[w].reset_index(drop=True), cc)
        # parity holds by construction: these numbers ARE the phone file's predictions (the sha256 is in the report)
        r = sc.ladder(old, new, fixtures_under_triage=a.fixtures_under_triage, parity_ok=True, latency_ok=device_ok(dev.get(k))); L = {}
        im, p = q["isic_val"]; o = champ["isic_val"].loc[im].reset_index(); L["isic_val"] = {"champion": lesion(o, o[pc].to_numpy(np.float64), C, o.case_id.values), "challenger": lesion(o, p, C, o.case_id.values)}
        for t in ("fitz_1_2", "fitz_3_4", "fitz_5_6", "unknown"):
            w = (old["val"]["d"].tone == t).values; L[f"val_{t}"] = {x: lesion(v["d"][w], v["P"][w], C, v["d"].case_id.values[w]) for x, v in (("champion", old["val"]), ("challenger", new["val"]))}
        fine = lambda v, need: v["champion"] is None or min(v["champion"]["n_malignant"], v["champion"]["n_benign"]) < need or v["challenger"]["auroc"] >= v["champion"]["auroc"] - 1e-9
        lo = bool(fine(L["isic_val"], 10) and all(fine(v, 50) for x, v in L.items() if x != "isic_val")); M = ("leaf_top1", "leaf_top3", "group_top1", "nll")
        out["candidates"][k] = r | {"replace_champion": final(r["items"], lo), "V5_lesion_ok": lo, "lesion_auroc": L, "rows": {s: len(v["y"]) for s, v in old.items()}, "scores": {s: {m: {"champion": sc.score(old[s])[m]["value"], "challenger": sc.score(new[s])[m]["value"]} for m in M} for s in old}}
    (R / "reports/v6/big_ladder.json").write_text(json.dumps(out, indent=1)); print(json.dumps({"missing": missing, **{k: {x: v[x] for x in ("replace_champion", "items", "not_measured", "V5_lesion_ok")} for k, v in out["candidates"].items()}}, indent=1))


def judge_pack(a):
    """V7-FINAL: any members, equal weights, on the files' own predictions. With MedSigLIP in the pack, SCIN and PAD-UFES-20 rows are left out (V6-MED)."""
    try: open("/proc/self/oom_score_adj", "w").write("1000")
    except OSError: pass
    import pandas as pd
    from ml.cv.ladder_v5 import lesion
    from ml.eval import scorecard as sc
    cc = json.loads((R / "reports/v4/classes_v4b0.json").read_text()); C = cc["classes"]; pc = [f"p_{c}" for c in C]; dev = json.loads(Path(a.device).read_text()) if a.device else {}
    champ = {s: pd.read_csv(D / f"data/processed/v5/preds/v4b0/{s}.csv", low_memory=False).drop_duplicates("img").set_index("img") for s in SETS}
    ms = a.members.split(","); med = "medsiglip" in ms; raw, shas, T = {}, {}, {}
    for m in ms:
        raw[m], shas[m] = load_model(m); assert raw[m]["val"][1].shape[1] == len(C), m; im, p = raw[m]["val"]; v = champ["val"].loc[im]
        k = ~v.source.isin(SEEN).values if m == "medsiglip" else np.ones(len(v), bool); T[m] = fit_T(p[k], [C.index(x) for x in v.y[k]]); raw[m] = {s: (i, temper(q, T[m])) for s, (i, q) in raw[m].items()}
    q = {s: blend([raw[m][s] for m in ms]) for s in SETS}; old, new = {}, {}
    for s in ("india_val", "val", "fitz_val"):
        im, p = q[s]; o = champ[s].loc[im].reset_index(); w = ~o.source.isin(SEEN).values if med else np.ones(len(o), bool); o = o[w].reset_index(drop=True); p = p[w]
        n = o[["img", "case_id", "y", "tone", "source"]].copy(); n[pc] = p; old[s], new[s] = sc.load(o, cc), sc.load(n, cc)
        if s == "val" and not med: w2 = (o.source == "scin").values; old["scin_val"], new["scin_val"] = sc.load(o[w2].reset_index(drop=True), cc), sc.load(n[w2].reset_index(drop=True), cc)
    r = sc.ladder(old, new, fixtures_under_triage=a.fixtures_under_triage, parity_ok=True, latency_ok=device_ok(dev.get(a.name))); L = {}
    im, p = q["isic_val"]; o = champ["isic_val"].loc[im].reset_index(); L["isic_val"] = {"champion": lesion(o, o[pc].to_numpy(np.float64), C, o.case_id.values), "challenger": lesion(o, p, C, o.case_id.values)}
    for t in ("fitz_1_2", "fitz_3_4", "fitz_5_6", "unknown"):
        w = (old["val"]["d"].tone == t).values; L[f"val_{t}"] = {x: lesion(v["d"][w], v["P"][w], C, v["d"].case_id.values[w]) for x, v in (("champion", old["val"]), ("challenger", new["val"]))}
    fine = lambda v, need: v["champion"] is None or min(v["champion"]["n_malignant"], v["champion"]["n_benign"]) < need or v["challenger"]["auroc"] >= v["champion"]["auroc"] - 1e-9
    lo = bool(fine(L["isic_val"], 10) and all(fine(v, 50) for x, v in L.items() if x != "isic_val")); M = ("leaf_top1", "leaf_top3", "group_top1", "nll")
    out = {"rule": "V7-FINAL", "members": ms, "scin_pad_left_out": med, "temperature": T, "files_sha256": shas, "views": 1, "champion": "v4b0",
           **r, "replace_champion": final(r["items"], lo), "V5_lesion_ok": lo, "lesion_auroc": L, "rows": {s: len(v["y"]) for s, v in old.items()},
           "scores": {s: {m: {"champion": sc.score(old[s])[m]["value"], "challenger": sc.score(new[s])[m]["value"]} for m in M} for s in old}}
    f = R / a.dir / f"{a.name}_ladder.json"; f.parent.mkdir(parents=True, exist_ok=True); f.write_text(json.dumps(out, indent=1)); print(json.dumps({x: out[x] for x in ("replace_champion", "items", "not_measured", "V5_lesion_ok", "india_val_top3", "tone_gap_top3", "suspicious_recall_p15")}, indent=1))


def main():
    a = argparse.ArgumentParser(); s = a.add_subparsers(dest="cmd", required=True); p = s.add_parser("predict"); j = s.add_parser("judge"); g = s.add_parser("import-kaggle"); k = s.add_parser("judge-pack")
    for x in ("--npz", "--file", "--report"): g.add_argument(x, required=True)
    g.add_argument("--model", required=True, choices=MODELS); g.add_argument("--sets", default="", help="only these sets (default: every set in the file)")
    p.add_argument("--model", required=True, choices=MODELS); p.add_argument("--file", required=True); p.add_argument("--sets", default=",".join(SETS)); p.add_argument("--threads", type=int, default=4)
    j.add_argument("--fixtures-under-triage", type=int, default=None); j.add_argument("--device", default="")
    k.add_argument("--members", required=True); k.add_argument("--name", required=True); k.add_argument("--dir", default="reports/v7"); k.add_argument("--fixtures-under-triage", type=int, default=None); k.add_argument("--device", default="")
    a = a.parse_args(); {"predict": predict, "judge": judge, "import-kaggle": import_kaggle, "judge-pack": judge_pack}[a.cmd](a)


if __name__ == "__main__":
    main()
