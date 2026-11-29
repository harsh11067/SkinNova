"""Skin gate v3: unpack the raw gate sources to small JPEGs + index (data/processed/gate/index.csv). Rules SG-sets in decisions.md.
Rows: path, mask ('' or png with the skin mask), kind (pos | neg | parsing), source, split (train/val/test by sha1 of the name; places365 = test only)."""
import hashlib
import io
import json
import tarfile

import numpy as np
import pandas as pd
from PIL import Image

from ml.common.paths import PROCESSED, RAW
from ml.cv.skin_gate import COCO, DTD, DTD_SKIN_LIKE, IMAGENETTE, coco_no_person

G = PROCESSED / "gate"
SKIN_IDS = [11, 12, 13, 14, 15]              # human_parsing_dataset: face, left/right leg, left/right arm
MINC_DROP = {"skin", "hair", "other"}        # may show a person
PLACES_N = 6000


def sp(name: str) -> str:
    h = int(hashlib.sha1(name.encode()).hexdigest()[:8], 16) % 10
    return "train" if h < 6 else "val" if h < 8 else "test"


def save(im, rel, side=320):
    p = G / rel
    if not p.exists():
        p.parent.mkdir(parents=True, exist_ok=True)
        im = im.convert("RGB"); im.thumbnail((side, side), Image.LANCZOS); im.save(p, "JPEG", quality=90)
    return str(p)


def main():
    import pyarrow.parquet as pq
    rows = []
    f = pq.ParquetFile(RAW / "gate" / "parsing0.parquet"); k = 0
    for b in f.iter_batches(64):
        for im_d, m_d in zip(b.column("image").to_pylist(), b.column("mask").to_pylist()):
            im = Image.open(io.BytesIO(im_d["bytes"])); m = np.asarray(Image.open(io.BytesIO(m_d["bytes"])).convert("L"))
            sk = Image.fromarray(np.isin(m, SKIN_IDS).astype(np.uint8) * 255)
            name = f"parsing/{k:05d}"; p = save(im, name + ".jpg")
            q = G / (name + ".png")
            if not q.exists():
                sk.thumbnail((320, 320), Image.NEAREST); sk.save(q)
            rows.append((p, str(q), "parsing", "human_parsing", sp(name))); k += 1
    print("parsing", k, flush=True)
    for fn in ("minc_train0", "minc_val", "minc_test"):
        pf = pq.ParquetFile(RAW / "gate" / f"{fn}.parquet"); meta = pf.schema_arrow.metadata or {}
        feats = json.loads(meta[b"huggingface"])["info"]["features"]; names = feats["label"]["names"]
        n = 0
        for b in pf.iter_batches(64):
            for im_d, l in zip(b.column("image").to_pylist(), b.column("label").to_pylist()):
                if names[l] in MINC_DROP:
                    continue
                nm = f"minc/{names[l]}/{fn}_{n:06d}"; n += 1
                rows.append((save(Image.open(io.BytesIO(im_d["bytes"])), nm + ".jpg"), "", "neg", f"minc_{names[l]}", sp(nm)))
        print(fn, n, names, flush=True)
    ann = json.loads((COCO / "annotations" / "instances_val2017.json").read_text())
    table = next(c["id"] for c in ann["categories"] if c["name"] == "dining table")
    tabs = {a["image_id"] for a in ann["annotations"] if a["category_id"] == table}
    for p in coco_no_person():
        nm = p.split("/")[-1]
        rows.append((save(Image.open(p), "coco/" + nm), "", "neg", "coco_table" if int(nm[:-4]) in tabs else "coco", sp(nm)))
    for p in sorted(DTD.rglob("*.jpg")):
        if p.parent.name not in DTD_SKIN_LIKE:
            rows.append((save(Image.open(p), f"dtd/{p.name}"), "", "neg", f"dtd_{p.parent.name}", sp(p.name)))
    for p in sorted(IMAGENETTE.rglob("*.JPEG")):
        rows.append((save(Image.open(p), f"imagenette/{p.stem}.jpg"), "", "neg", "imagenette", sp(p.name)))
    print("coco/dtd/imagenette done", len(rows), flush=True)
    with tarfile.open(RAW / "gate" / "places_val_256.tar") as t:
        mem = sorted((m for m in t.getmembers() if m.isfile() and m.name.endswith(".jpg")), key=lambda m: hashlib.sha1(m.name.encode()).hexdigest())[:PLACES_N]
        for m in mem:
            rows.append((save(Image.open(io.BytesIO(t.extractfile(m).read())), "places/" + m.name.split("/")[-1]), "", "neg", "places365", "test"))
    df = pd.DataFrame(rows, columns=["path", "mask", "kind", "source", "split"])
    df.to_csv(G / "index.csv", index=False)
    print(df.assign(s=df.source.str.split("_").str[0]).groupby(["s", "split"]).size().unstack(fill_value=0))


if __name__ == "__main__":
    main()
