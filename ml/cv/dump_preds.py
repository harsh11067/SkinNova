"""Scorecard CSVs (ml/eval/scorecard.py) for a v4/v5 checkpoint: 4-view TTA, temperature fitted on `val` (as compare_v4). Val sets only; `--test` needs --confirm-once.
  python -m ml.cv.dump_preds --tag _v4b0      → data/processed/v5/preds/<tag>/{india_val,val,scin_val,fitz_val}.csv"""
import argparse
import sys

import pandas as pd

from ml.common.paths import PROCESSED
from ml.cv.compare_v4 import V, fit_T, load_v4
from ml.cv.train_v4 import OUT, logits


def main():
    a = argparse.ArgumentParser(); a.add_argument("--tag", required=True); a.add_argument("--test", action="store_true"); a.add_argument("--confirm-once", action="store_true"); a = a.parse_args()
    if a.test and not a.confirm_once:
        sys.exit("india_test is read once, on the adopted model (CV9): add --confirm-once")
    m, k = load_v4(a.tag); cl = k["classes"]; get = lambda s: pd.read_csv(OUT / f"{s}.csv", low_memory=False); lg = lambda d: logits(m, d, k["size"], mean=k["mean"], std=k["std"], views=V)
    va = get("val"); Lv = lg(va); T = fit_T(Lv, [cl.index(c) for c in va.cls]); d = PROCESSED / "v5" / "preds" / a.tag.strip("_"); d.mkdir(parents=True, exist_ok=True)
    def write(name, df, L):
        o = pd.DataFrame((L / T).softmax(1).numpy(), columns=[f"p_{c}" for c in cl]).assign(case_id=df.group_id.values, y=df.cls.values, tone=df.tone.values, source=df.source.values, body_part=df.body_part.values, img=df.img.values)
        o.to_csv(d / f"{name}.csv", index=False); print(name, len(o))
    if a.test:
        t = get("india_test"); write("india_test", t, lg(t)); return
    write("val", va, Lv); s = (va.source == "scin").values; write("scin_val", va[s], Lv[s])
    for n in ("india_val", "fitz_val"):
        t = get(n); write(n, t, lg(t))


if __name__ == "__main__":
    main()
