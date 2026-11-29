#!/usr/bin/env bash
# SCIN photos of cases without a consensus label (CC BY 4.0, public bucket): distillation input only (V5-unl). Shrunk to ≤ 1024 px on arrival. Restart-safe.
cd "$(dirname "$0")/.."; exec nice -n 19 .venv/bin/python - <<'PY'
import io, shutil, sys, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import pandas as pd
from PIL import Image
raw = Path("data/raw/scin"); out = Path("data/raw/scin_unlabelled"); out.mkdir(exist_ok=True)
s = pd.read_csv(raw / "scin_cases.csv"); l = pd.read_csv(raw / "scin_labels.csv")
lab = set(l[l.weighted_skin_condition_label.fillna("{}") != "{}"].case_id); todo = []
for r in s[~s.case_id.isin(lab)].itertuples():
    for k in ("image_1_path", "image_2_path", "image_3_path"):
        p = getattr(r, k)
        if isinstance(p, str) and not (out / f"{r.case_id}__{Path(p).stem}.jpg").exists():
            todo.append((r.case_id, p))
print("todo", len(todo), flush=True)
def get(t):
    if shutil.disk_usage("/mnt/c").free < 4e9:
        return "disk"
    for _ in range(3):
        try:
            b = urllib.request.urlopen("https://storage.googleapis.com/dx-scin-public-data/" + t[1], timeout=60).read()
            im = Image.open(io.BytesIO(b)).convert("RGB"); im.thumbnail((1024, 1024), Image.LANCZOS)
            f = out / f"{t[0]}__{Path(t[1]).stem}.jpg"; tmp = f.with_suffix(".tmp"); im.save(tmp, "JPEG", quality=92); tmp.rename(f); return "ok"
        except Exception as e:
            err = repr(e)
    return "err " + err[:80]
from collections import Counter
c = Counter()
with ThreadPoolExecutor(3) as ex:
    for i, r in enumerate(ex.map(get, todo)):
        c[r] += 1
        if i % 500 == 0: print(i, dict(c), flush=True)
print("FETCH_DONE", dict(c), "on disk", len(list(out.glob("*.jpg"))), flush=True)
PY
