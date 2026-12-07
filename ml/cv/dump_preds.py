"""Scorecard CSVs (ml/eval/scorecard.py) for a v4/v5 checkpoint: 4-view TTA, temperature fitted on `val` (as compare_v4). Val sets only; `--test` needs --confirm-once.
  python -m ml.cv.dump_preds --tag _v4b0      → data/processed/v5/preds/<tag>/{india_val,val,scin_val,fitz_val}.csv"""
import argparse
import sys
from pathlib import Path

import pandas as pd

from ml.common.paths import PROCESSED, RAW
from ml.cv.compare_v4 import V, fit_T, load_v4
from ml.cv.train_v4 import OUT, logits


def tones(df):
    """India sets: Fitzpatrick from the metadata, III and IV kept apart (rule V5-tone); other sets: the 3 bins."""
    f = df.fst.fillna("").astype(str).str.extract(r"(\d)")[0] if "fst" in df else pd.Series([None] * len(df), index=df.index)
    m = f.map({"1": "fitz_1", "2": "fitz_2", "3": "fitz_3", "4": "fitz_4", "5": "fitz_5_6", "6": "fitz_5_6"})
    return m.where((df.source == "dermacon_in") & m.notna(), df.tone).values


def main():
    a = argparse.ArgumentParser(); a.add_argument("--tag", required=True); a.add_argument("--test", action="store_true"); a.add_argument("--confirm-once", action="store_true"); a.add_argument("--split", default="v4", help="split folder; v4b0 = v4_run1 (its 35-class labels)"); a = a.parse_args()
    if a.test and not a.confirm_once:
        sys.exit("india_test is read once, on the adopted model (CV9): add --confirm-once")
    m, k = load_v4(a.tag); cl = k["classes"]; get = lambda s: pd.read_csv(OUT.parent / a.split / f"{s}.csv", low_memory=False); lg = lambda d: logits(m, d, k["size"], mean=k["mean"], std=k["std"], views=V)
    va = get("val"); Lv = lg(va); T = fit_T(Lv, [cl.index(c) for c in va.cls]); d = PROCESSED / "v5" / "preds" / a.tag.strip("_"); d.mkdir(parents=True, exist_ok=True)
    def write(name, df, L):
        o = pd.DataFrame((L / T).softmax(1).numpy(), columns=[f"p_{c}" for c in cl]).assign(case_id=df.group_id.values, y=df.cls.values, tone=tones(df), certainty=df.certainty.values if "certainty" in df else 5, source=df.source.values, body_part=df.body_part.values, img=df.img.values, **{c: df[c].values for c in ("age", "descriptors") if c in df})
        o.to_csv(d / f"{name}.csv", index=False); print(name, len(o))
    if a.test:
        old = d / "val.csv"   # same method as the saved validation files: their probabilities must come back
        if old.exists():
            o = pd.read_csv(old, low_memory=False); pv = (Lv / T).softmax(1).numpy(); idx = {x: i for i, x in enumerate(va.img)}; rows = [idx[x] for x in o.img]
            dp = float(abs(pv[rows] - o[[f"p_{c}" for c in cl]].to_numpy()).max()); print("REPRO val rows", len(rows), "max |dp|", dp, "T", float(T), flush=True); assert dp < 1e-3, "not the method of the saved val files"
        t = get("india_test"); write("india_test", t, lg(t)); return
    write("val", va, Lv); s = (va.source == "scin").values; write("scin_val", va[s], Lv[s])
    for n in ("india_val", "fitz_val"):
        t = get(n)
        if n == "india_val":
            md = pd.read_csv(RAW / "dermacon_in" / "Skin_Metadata.csv"); md = md.assign(stem=md.Image_name.str.rsplit(".", n=1).str[0]).set_index("stem"); st = [Path(p).stem for p in t.path]
            t["certainty"], t["age"], t["descriptors"] = md.Confidence[st].values, md.Age[st].values, md.Descriptors[st].values
        write(n, t, lg(t))


if __name__ == "__main__":
    main()
