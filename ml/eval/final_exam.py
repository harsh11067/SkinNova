"""V7-FINAL final exam (docs/rules.md "V7-FINAL"): india_test (766 photos, unopened until now) is read ONCE, for exactly two candidates:
  v4b0  the app's built-in model: its india_test scorecard CSV from `python -m ml.cv.dump_preds --tag _v4b0 --test --confirm-once`
        (4 views, temperature from val: the same method as its india_val numbers);
  pack  the chosen pack's int8 phone files (one view each), temperatures exactly as fitted on val in reports/v7/<name>_ladder.json, equal weights.
The goal is met iff the pack's india_test top 3 (35 classes) >= 0.820. Patient-bootstrap CIs and the paired difference are printed.
Writes reports/v7/final_exam.json and refuses to run a second time; nothing is chosen again afterwards.

  .venv-export/bin/python -m ml.eval.final_exam --ladder reports/v7/v7pack_ladder.json \
      --file dinov2b=models/big/dinov2b_int8.tflite --file dinov2b48=models/big/dinov2b48_int8.tflite --file medsiglip=models/big/medsiglip48_int8.tflite --confirm-once
Pack predictions are cached (restart-safe, before any label is read) in <data>/processed/v7/final_exam/<member>.npz; MedSigLIP outputs stay there (private, never in git).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from ml.eval.big_judge import D, R, blend, sha, temper

GOAL = 0.820
REPORT = R / "reports/v7/final_exam.json"
CACHE = D / "data/processed/v7/final_exam"


def split_imgs() -> list[str]:
    import pandas as pd
    return pd.read_csv(D / "data/splits/v4/india_test.csv", usecols=["img"]).img.astype(str).tolist()


def predict(member: str, file: Path, want_sha: str, imgs: list[str], threads: int = 4) -> np.ndarray:
    """The file's own one-view probabilities on india_test, in split order (same preprocessing as big_judge.predict). Restart-safe cache."""
    h = sha(file)
    if h != want_sha: raise ValueError(f"{member}: {file} is not the judged file ({h[:12]} != {want_sha[:12]})")
    CACHE.mkdir(parents=True, exist_ok=True); f = CACHE / f"{member}.npz"; P = []
    if f.exists():
        z = np.load(f, allow_pickle=False); assert str(z["sha256"]) == h and list(z["img"]) == imgs[:len(z["P"])], f"{f}: another file or photo list"; P = list(z["P"])
    if len(P) < len(imgs):
        from PIL import Image
        from ai_edge_litert.interpreter import Interpreter
        from ml.cv.train_v4 import tf_eval
        it = Interpreter(str(file), num_threads=threads); it.allocate_tensors(); i, o = it.get_input_details()[0], it.get_output_details()[0]; tf = tf_eval(int(i["shape"][1]), (0, 0, 0), (1, 1, 1))
        def save(): t = f.with_suffix(".tmp.npz"); np.savez(t, img=np.array(imgs[:len(P)], dtype=str), P=np.stack(P).astype(np.float32), sha256=np.array(h)); t.replace(f)
        for j in range(len(P), len(imgs)):
            p = imgs[j]; x = tf(Image.open(p if p.startswith("/") else D / p).convert("RGB")).permute(1, 2, 0).numpy()[None].astype(np.float32)
            it.set_tensor(i["index"], x); it.invoke(); P.append(it.get_tensor(o["index"])[0].copy())
            if j % 50 == 49: save(); print(member, j + 1, "/", len(imgs), flush=True)
        save()
    return np.stack(P).astype(np.float64)


def score(champ, pack_P: np.ndarray, cc: dict) -> dict:
    """Both candidates on the same photos: scorecard metrics with patient-bootstrap CIs, the paired top-3 difference and the goal (pure, tested)."""
    from ml.eval import scorecard as sc
    pc = [f"p_{c}" for c in cc["classes"]]
    if pack_P.shape != (len(champ), len(pc)): raise ValueError("pack probabilities do not match the champion's rows")
    new = champ.copy(); new[pc] = pack_P; Lo, Ln = sc.load(champ, cc), sc.load(new, cc); so, sn = sc.score(Lo), sc.score(Ln)
    h3 = lambda L: (L["top"] == L["y"][:, None]).any(1)
    by_tone = {}
    for t in sorted(champ.tone.fillna("unknown").astype(str).unique()):
        m = (champ.tone.fillna("unknown").astype(str) == t).values
        by_tone[t] = {"n": int(m.sum()), "v4b0_top3": float(h3(Lo)[m].mean()), "pack_top3": float(h3(Ln)[m].mean())}
    M = ("leaf_top1", "leaf_top3", "group_top1", "nll")
    top3 = sn["leaf_top3"]["value"]
    return {"n": int(len(champ)), "patients": int(Lo["case"].max() + 1),
            "v4b0": {m: so[m] for m in M}, "pack": {m: sn[m] for m in M},
            "pack_minus_v4b0_top3": sc.paired(Lo, Ln, h3(Lo), h3(Ln)),
            "suspicious": {"v4b0": so.get("suspicious"), "pack": sn.get("suspicious")}, "top3_by_tone": by_tone,
            "goal": f"pack india_test top 3 >= {GOAL}", "pack_top3": top3, "goal_met": bool(top3 >= GOAL - 1e-12)}


def main(argv=None):
    a = argparse.ArgumentParser(); a.add_argument("--ladder", required=True); a.add_argument("--file", action="append", required=True, help="member=path")
    a.add_argument("--confirm-once", action="store_true"); a.add_argument("--threads", type=int, default=4)
    a.add_argument("--report", default=str(REPORT)); a.add_argument("--rule", default="V7-FINAL final exam"); a = a.parse_args(argv); rep = Path(a.report)
    if not a.confirm_once: sys.exit("india_test is read once, for v4b0 and the chosen pack (V7-FINAL): add --confirm-once")
    if rep.exists(): sys.exit(f"{rep} exists: this exam has been run; nothing is run or chosen again")
    import pandas as pd
    from ml.common.paths import report_meta
    lad = json.loads(Path(a.ladder).read_text()); ms = lad["members"]; files = dict(x.split("=", 1) for x in a.file)
    if sorted(files) != sorted(ms): raise ValueError(f"files for {sorted(files)}, the judged pack is {ms}")
    imgs = split_imgs()
    ch = R / "data/processed/v5/preds/v4b0/india_test.csv"
    if not ch.exists(): ch = D / "data/processed/v5/preds/v4b0/india_test.csv"
    if not ch.exists(): sys.exit("v4b0's india_test CSV is missing: run `python -m ml.cv.dump_preds --tag _v4b0 --test --confirm-once` first")
    champ = pd.read_csv(ch, low_memory=False)
    if champ.img.astype(str).tolist() != imgs: raise ValueError("v4b0's CSV is not india_test in split order")
    P = {m: temper(predict(m, Path(files[m]), lad["files_sha256"][m], imgs, a.threads), lad["temperature"][m]) for m in ms}
    _, q = blend([(imgs, P[m]) for m in ms])
    cc = json.loads((R / "reports/v4/classes_v4b0.json").read_text())
    out = {"rule": a.rule, **report_meta(model_sha=",".join(f"{m}:{lad['files_sha256'][m]}" for m in ms)),
           "ladder": str(Path(a.ladder)), "members": ms, "temperature": {m: lad["temperature"][m] for m in ms}, "views": {"v4b0": 4, "pack": 1},
           "pack_was_default": lad.get("replace_champion"), **score(champ, q, cc)}
    rep.parent.mkdir(parents=True, exist_ok=True); rep.write_text(json.dumps(out, indent=1))
    print(json.dumps({k: out[k] for k in ("n", "patients", "pack_top3", "goal_met", "pack_minus_v4b0_top3")}, indent=1))
    print("v4b0 top3", out["v4b0"]["leaf_top3"], "\npack top3", out["pack"]["leaf_top3"])


if __name__ == "__main__":
    main()
