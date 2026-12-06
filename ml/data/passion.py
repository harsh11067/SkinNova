"""PASSION (rules V7-P-split, V7-P-map, V7-P-eval, ND-passion). Local only: nothing here may be packed for Kaggle or pushed.

  python -m ml.data.passion subjects   # data/splits/passion_subjects.csv from label.csv alone (frozen on first write)
  python -m ml.data.passion check      # images ↔ label.csv after extraction; writes data/raw/passion/.done
  python -m ml.data.passion evalsets   # data/splits/v4/passion_{val,test}_all.csv: every photo of the split's subjects, 4-way truth (V7-P-eval)
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

from ml.common.paths import RAW, SEED, SPLITS
from ml.data.taxonomy_v3 import EXCLUDE, GROUP_OF, GROUPS

ROOT = RAW / "passion"
META = ROOT / "meta" / "label.csv"
SUBJ = SPLITS / "passion_subjects.csv"
CATS = ["Fungal", "Eczema", "Scabies", "Others"]
TONE = {"1": "fitz_1_2", "2": "fitz_1_2", "3": "fitz_3_4", "4": "fitz_3_4", "5": "fitz_5_6", "6": "fitz_5_6"}


def labels() -> pd.DataFrame:
    d = pd.read_csv(META, dtype={"subject_id": str, "fitzpatrick": str})
    d["impetig"] = d.impetig.fillna(0).astype(float).astype(int)
    assert d.subject_id.is_unique and set(d.conditions_PASSION) <= set(CATS)
    return d


def subjects() -> pd.DataFrame:
    """V7-P-split: 70/15/15 by subject, stratified by condition × impetigo, seed 3407. Frozen: a second call must reproduce the file exactly."""
    from sklearn.model_selection import train_test_split
    d = labels(); strat = d.conditions_PASSION + "|" + d.impetig.astype(str)
    tr, rest = train_test_split(d.subject_id, test_size=0.30, stratify=strat, random_state=SEED)
    va, te = train_test_split(rest, test_size=0.50, stratify=strat[rest.index], random_state=SEED)
    sp = pd.Series("train", index=d.subject_id); sp[va.values] = "passion_val"; sp[te.values] = "passion_test"
    out = d[["subject_id", "conditions_PASSION", "impetig", "fitzpatrick", "country"]].assign(split=sp[d.subject_id].values).sort_values("subject_id")
    if SUBJ.exists():
        old = pd.read_csv(SUBJ, dtype={"subject_id": str, "fitzpatrick": str})
        assert old[["subject_id", "split"]].equals(out[["subject_id", "split"]].reset_index(drop=True)), "passion_subjects.csv differs from a fresh split: frozen file wins, investigate"
        return old
    SUBJ.parent.mkdir(parents=True, exist_ok=True); out.to_csv(SUBJ, index=False)
    return out


def soft_label(cond: str, imp: int) -> dict | None:
    """V7-P-map. None = excluded from training."""
    if imp == 1 or cond == "Others":
        return None
    if cond == "Eczema":
        return {"eczema_atopic": 1.0}
    if cond == "Scabies":
        return {"scabies": 1.0}
    if cond == "Fungal":
        rest = [l for l in GROUPS["fungal"] if l != "tinea"]
        return {"tinea": 0.7, **{l: 0.3 / len(rest) for l in rest}}
    raise ValueError(cond)


def images() -> pd.DataFrame:
    fs = sorted(p for p in (ROOT / "images").rglob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    return pd.DataFrame({"path": [str(p) for p in fs], "subject_id": [p.name.split("_")[0] for p in fs]})


def rows() -> list[dict]:
    """build_v4 rows (training-label view). Excluded subjects get leaf EXCLUDE and are dropped by enumerate."""
    lab = labels().set_index("subject_id"); im = images(); out = []
    for r in im.itertuples():
        if r.subject_id not in lab.index:
            continue
        L = lab.loc[r.subject_id]; s = soft_label(L.conditions_PASSION, int(L.impetig))
        leaf = EXCLUDE if s is None else max(s, key=s.get)
        out.append({"path": r.path, "source": "passion", "source_label": f"{L.conditions_PASSION}{'+impetigo' if L.impetig else ''}", "group_id": f"passion:{r.subject_id}",
                    "leaf": leaf, "soft": json.dumps(s or {EXCLUDE: 1.0}), "tone": TONE.get(str(L.fitzpatrick), "unknown"), "fst": f"FST{L.fitzpatrick}", "consensus": True})
    return out


def check():
    lab = labels(); im = images()
    assert len(im), "no images extracted"
    no_lab = sorted(set(im.subject_id) - set(lab.subject_id)); no_img = sorted(set(lab.subject_id) - set(im.subject_id))
    rep = {"images": len(im), "subjects_with_images": im.subject_id.nunique(), "image_subjects_not_in_label_csv": len(no_lab), "label_subjects_without_images": len(no_img),
           "per_condition_images": im.merge(lab, on="subject_id").conditions_PASSION.value_counts().to_dict()}
    print(json.dumps(rep, indent=1)); (ROOT / ".done").write_text(json.dumps(rep))


def evalsets():
    """V7-P-eval rows: every photo of passion_val / passion_test subjects (Others and impetigo included), 4-way truth. Copies of these photos that are in
    training are removed by build_v4 split for the labelled ones; the excluded ones never train."""
    from ml.data.normalize import process          # same 512 px copy as every other set (content-addressed, so shared with build_v4)
    sub = subjects(); im = images().merge(sub, on="subject_id")
    for s in ("passion_val", "passion_test"):
        d = im[im.split == s].assign(cat=lambda x: x.conditions_PASSION, tone=lambda x: x.fitzpatrick.astype(str).map(TONE).fillna("unknown")).reset_index(drop=True)
        r = [process({"path": p}) for p in d.path]; bad = [x["path"] for x in r if x.get("error")]
        assert not bad, f"{s}: unreadable {bad[:3]}"
        d["img"] = [x["img"] for x in r]
        d[["img", "path", "subject_id", "cat", "impetig", "fitzpatrick", "tone"]].to_csv(SPLITS / "v4" / f"{s}_all.csv", index=False); print(s, len(d), d.subject_id.nunique())


def split35(base: str = "v4_run1", out: str = "v7p35"):
    """V7-LP data: the champion's 35-class world (data/splits/v4_run1) + the PASSION training photos that survived build_v4's copy check
    (data/splits/v4/train.csv, source passion), labels re-mapped from the leaf-level V7-P-map soft labels with the champion's leaf_to_class."""
    import shutil
    from ml.common.paths import REPORTS
    src, dst = SPLITS / base, SPLITS / out; dst.mkdir(parents=True, exist_ok=True)
    cj = json.loads((REPORTS / "v4" / "classes_v4b0.json").read_text()); assert cj["classes"] == json.loads((src / "classes.json").read_text())["classes"]
    for f in ("classes.json", "unlabelled.csv", "india_val.csv", "val.csv", "fitz_val.csv", "isic_val.csv"):
        if (src / f).exists(): shutil.copy(src / f, dst / f)
    tr = pd.read_csv(src / "train.csv", low_memory=False); p48 = pd.read_csv(SPLITS / "v4" / "train.csv", low_memory=False); p = p48[p48.source == "passion"].copy()
    assert len(p) and not (tr.source == "passion").any()
    lab = labels().set_index("subject_id"); l2c = cj["leaf_to_class"]
    def soft35(gid):
        L = lab.loc[gid.split(":", 1)[1]]; s = soft_label(L.conditions_PASSION, int(L.impetig)); o: dict = {}
        for k, v in s.items(): o[l2c[k]] = round(o.get(l2c[k], 0) + v, 5)
        return o
    so = p.group_id.map(soft35); p["soft"] = so.map(json.dumps); p["cls"] = so.map(lambda o: max(o, key=o.get))
    assert set(p.cls) <= set(cj["classes"]) and (so.map(lambda o: abs(sum(o.values()) - 1) < 1e-3)).all()
    allv = pd.concat([tr, p[tr.columns.intersection(p.columns)]], ignore_index=True)
    allv.to_csv(dst / "train.csv", index=False)
    rep = {"base_train": len(tr), "passion_train_photos": len(p), "passion_train_subjects": int(p.group_id.nunique()), "passion_cls": p.cls.value_counts().to_dict()}
    (dst / "README.json").write_text(json.dumps({**rep, "note": "trained with PASSION: local only (ND-passion)"}, indent=1)); print(json.dumps(rep, indent=1))


def kd35(out: str = "v7p35", tags=("_t_dinov2b", "_t_monet")):
    """V7-LP targets: the 35-class pair's outputs on the PASSION training photos (same code and views as on Kaggle: teacher_logits / logits id+h),
    appended to the existing V6-KD35 files → models/cv/teacher_logits<tag>_p.npz (local only)."""
    import torch
    from ml.common.paths import MODELS
    from ml.cv.compare_v4 import load_v4
    from ml.cv.train_v4 import logits
    base = MODELS.parent / "kaggle_kernels" / "v6_kd35_data" if (MODELS.parent / "kaggle_kernels").exists() else None
    base = base or __import__("pathlib").Path.home() / "skinnova-data" / "kaggle_kernels" / "v6_kd35_data"
    tr = pd.read_csv(SPLITS / out / "train.csv", low_memory=False); p = tr[tr.source == "passion"].reset_index(drop=True)
    for t in tags:
        old = np.load(base / f"teacher_logits{t}.npz", allow_pickle=False); m, k = load_v4(t); assert list(k["classes"]) == list(old["classes"])
        assert not set(p.img) & set(old["img_train"].tolist())
        L = logits(m, p, k["size"], mean=k["mean"], std=k["std"], views=("id", "h")).half().numpy(); assert np.isfinite(L).all()
        o = {f: old[f] for f in old.files}; o["img_train"] = np.concatenate([old["img_train"], p.img.values.astype(str)]); o["L_train"] = np.concatenate([old["L_train"], L])
        np.savez(MODELS / "cv" / f"teacher_logits{t}_p.npz", **o); print(t, "passion photos", len(p), flush=True)
        del m; torch.cuda.empty_cache()


def cat_probs(P: np.ndarray, classes: list[str], group: dict) -> np.ndarray:
    """(N, C) class probabilities → (N, 4) in CATS order. `group`: class → group (classes.json); other_<group> classes belong to their group."""
    g = lambda c: group.get(c, GROUP_OF.get(c, c.replace("other_", "")))
    M = np.zeros((len(classes), 4))
    for i, c in enumerate(classes):
        M[i, 0 if g(c) == "fungal" else 1 if g(c) == "eczema" else 2 if c == "scabies" else 3] = 1
    return P @ M


def score(Q: np.ndarray, d: pd.DataFrame, nb: int = 1000) -> dict:
    """4-way accuracy / balanced accuracy with patient-bootstrap 95 % intervals; by FST and impetigo flag."""
    y = d.cat.map(CATS.index).values; pr = Q.argmax(1); ok = pr == y; subj = pd.factorize(d.subject_id)[0]
    def bal(m): return float(np.mean([ok[m & (y == k)].mean() for k in range(4) if (m & (y == k)).sum()]))
    rows = [np.where(subj == g)[0] for g in range(subj.max() + 1)]; rng = np.random.default_rng(SEED); A, B = [], []
    for _ in range(nb):
        i = np.concatenate([rows[g] for g in rng.integers(0, len(rows), len(rows))]); A.append(ok[i].mean()); B.append(np.mean([ok[i][y[i] == k].mean() for k in range(4) if (y[i] == k).any()]))
    al = np.ones(len(y), bool)
    out = {"n_photos": int(len(y)), "n_subjects": int(len(rows)), "accuracy": float(ok.mean()), "accuracy_ci95": [float(v) for v in np.quantile(A, [.025, .975])],
           "balanced_accuracy": bal(al), "balanced_ci95": [float(v) for v in np.quantile(B, [.025, .975])],
           "per_category_recall": {c: float(ok[y == k].mean()) for k, c in enumerate(CATS) if (y == k).any()},
           "confusion": pd.crosstab(pd.Series(y).map(dict(enumerate(CATS))), pd.Series(pr).map(dict(enumerate(CATS)))).to_dict()}
    for t in sorted(d.tone.unique()):
        m = (d.tone == t).values; out[f"accuracy_{t}"] = [float(ok[m].mean()), int(m.sum())] if m.sum() >= 10 else ["n<10", int(m.sum())]
    for v in (0, 1):
        m = (d.impetig == v).values; out[f"accuracy_impetigo_{v}"] = [float(ok[m].mean()), int(m.sum())] if m.sum() >= 10 else ["n<10", int(m.sum())]
    return out


if __name__ == "__main__":
    for st in sys.argv[1:]:
        {"subjects": lambda: print(subjects().split.value_counts().to_dict()), "check": check, "evalsets": evalsets, "split35": split35, "kd35": kd35}[st]()
