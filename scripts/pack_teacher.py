"""Private Kaggle pack for the v4 teachers: train / val / india_val / unlabelled images + split CSVs + the code. No test split, no DDI, no PASSION (their terms forbid re-hosting)."""
import json, sys, tarfile
from pathlib import Path
import pandas as pd
R = Path(__file__).resolve().parents[1]; K = Path(sys.argv[1]); V = R / "data/splits/v4"; SETS = ("train", "val", "india_val", "isic_val", "unlabelled"); imgs, names = set(), {}
for s in SETS:
    d = pd.read_csv(V / f"{s}.csv", low_memory=False); assert not d.img.str.startswith("/").any(), s; imgs |= set(d.img); names[s] = d
test = set().union(*(set(pd.read_csv(V / f"{s}.csv", usecols=["img"]).img) for s in ("test", "india_test", "fitz_test", "external_bd", "isic_test", "openset"))); assert not imgs & test, "a test image would be uploaded"
for s in SETS: assert not names[s].get("source", pd.Series(dtype=str)).astype(str).str.lower().isin(["ddi", "passion"]).any()
with tarfile.open(K / "images.bin", "w") as t:
    for i in sorted(imgs): t.add((R / i).resolve(), arcname=i)
with tarfile.open(K / "code.bin", "w") as t:
    for s in SETS:
        d = names[s].drop(columns=[c for c in ("path", "group_id", "case") if c in names[s]]); p = K / f"{s}.csv"; d.to_csv(p, index=False); t.add(p, arcname=f"data/splits/v4/{s}.csv"); p.unlink()
    t.add(V / "classes.json", arcname="data/splits/v4/classes.json")
    for p in sorted((R / "ml").rglob("*.py")):
        if "notebooks" not in p.parts and "tests" not in p.parts: t.add(p, arcname=str(p.relative_to(R)))
(K / "dataset-metadata.json").write_text(json.dumps({"title": "skinnova-v5-teacher-pack", "id": "harsh11067/skinnova-v5-teacher-pack", "licenses": [{"name": "other"}]}))
print(len(imgs), "images", sum(p.stat().st_size for p in K.glob("*.bin")) // 10**6, "MB")
