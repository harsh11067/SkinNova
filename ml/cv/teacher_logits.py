"""Teacher outputs for distillation + CV1: logits on train, unlabelled, val, india_val (mean of id + h views). Never a test set.
  python -m ml.cv.teacher_logits --tag _t_dinov2b → models/cv/teacher_logits<tag>.npz"""
import argparse

import numpy as np
import pandas as pd

from ml.common.paths import MODELS
from ml.cv.compare_v4 import load_v4
from ml.cv.train_v4 import OUT, logits


def main():
    a = argparse.ArgumentParser(); a.add_argument("--tag", required=True); a.add_argument("--limit", type=int, default=0)
    a.add_argument("--sets", default="train,unlabelled,val,india_val,isic_val"); a.add_argument("--out", default=""); a = a.parse_args(); m, k = load_v4(a.tag); o = {"classes": np.array(k["classes"])}
    for s in a.sets.split(","):
        d = pd.read_csv(OUT / f"{s}.csv", low_memory=False); d = d.head(a.limit) if a.limit else d; o[f"img_{s}"] = d.img.values.astype(str); o[f"L_{s}"] = logits(m, d, k["size"], mean=k["mean"], std=k["std"], views=("id", "h")).half().numpy(); print(s, len(d), flush=True)
    np.savez(MODELS / "cv" / (a.out or f"teacher_logits{a.tag}.npz"), **o)


if __name__ == "__main__":
    main()
