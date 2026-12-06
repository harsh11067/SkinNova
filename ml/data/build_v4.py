"""v4 data pipeline (docs/data_v4.md, rules in docs/decisions.md 2026-11-29). Output: data/processed/v4/* and data/splits/v4/*.csv

  python -m ml.data.build_v4 enumerate   # every source → labeled.csv (leaf, soft label, licence, phone_photo, tone, group id)
  python -m ml.data.build_v4 normalize   # 512 px copies + hashes (old images reuse their v2 hashes)
  python -m ml.data.build_v4 dedupe      # DINOv2 kNN + pHash candidates → ORB/RANSAC-verified copies, across ALL datasets
  python -m ml.data.build_v4 split       # frozen eval sets, D-leak hard fail, leaf floor (D-leaf), reports/v4/data_v4.json

Eval sets are frozen on first write and only ever re-read: india_val/india_test (DermaCon-IN by Subject_ID 15/15, stratified by Sub_class),
fitz_val/fitz_test (Fitzpatrick17k 10/10 by copy group), openset (held-out conditions, never trained), and the old val/test/external sets.
"""
from __future__ import annotations

import ast
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from ml.common.paths import PROCESSED, RAW, REPO, REPORTS, SEED, SPLITS, report_meta
from ml.data.build_label_map import slug_of
from ml.data.taxonomy_v3 import (ALWAYS_SHIP, EXCLUDE, FOLDERS, GROUP_OF, GROUPS, HELD, NO_OLD, OLD, all_leaves, leaf_of, slug_leaf)

V4 = PROCESSED / "v4"
OUT = SPLITS / "v4"
REP = REPORTS / "v4"
LIC = {"dermacon_in": "CC BY-NC-SA 4.0", "fitzpatrick17k": "CC BY-NC-SA 3.0", "scin": "CC BY 4.0", "pad_ufes20": "CC BY 4.0", "mgmitesh": "CC BY 4.0 (page; mixed)",
       "pacificrm": "DermNet NC", "dermnet": "CC BY-NC-ND 4.0 (Kaggle page)", "sd198": "unknown (DermQuest)", "isic_clinical": "CC BY-NC / CC BY / CC0 (per image)", "skindisnet": "CC BY-NC 4.0", "skindiseasebd": "CC BY-NC 4.0", "atlas31": "unstated (atlas + ISIC)",
       "msldv2": "CC BY-NC 4.0", "passion": "PASSION Data Public License (non-commercial; local only, ND-passion)"}
PHONE = {"dermacon_in", "scin", "pad_ufes20", "skindisnet", "skindiseasebd", "passion"}
MIN_LEAF, MIN_PHONE = 300, 60      # D-leaf (pre-registered)
EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def one_hot(leaf):
    return json.dumps({leaf: 1.0})


def old_rows() -> list[dict]:
    """Everything already normalised for v2 (manifest.csv), relabelled to leaves. SCIN is rebuilt below with soft labels."""
    m = pd.read_csv(PROCESSED / "manifest.csv", low_memory=False)
    rows = []
    for r in m[m.source != "scin"].itertuples():
        if r.source in ("pacificrm", "mgmitesh"):
            slug = slug_of(r.path)
            leaf = slug_leaf(slug, r.source, r.source_label)
        else:
            src = {"ACK": "actinic keratosis", "BCC": "basal cell carcinoma", "SEK": "seborrheic keratosis", "NEV": "nevus", "MEL": "melanoma",
                   "SCC": "squamous cell carcinoma"}.get(r.source_label, r.source_label.split(" (")[0])
            leaf = leaf_of(src, EXCLUDE) if r.source_label != "Dermatitis" else EXCLUDE
        rows.append({"path": r.path, "img": r.img, "sha1": r.sha1, "phash": r.phash, "dhash": r.dhash, "phash_dih": r.phash_dih, "w": r.w, "h": r.h,
                     "source": r.source, "source_label": r.source_label, "group_id": r.group_id, "leaf": leaf, "soft": one_hot(leaf),
                     "tone": r.skin_tone if isinstance(r.skin_tone, str) else "unknown", "old_drop": isinstance(r.drop_reason, str) and r.drop_reason != ""})
    return rows


def scin_rows() -> list[dict]:
    """ALL labelled SCIN cases (not only weight ≥ 0.5): soft target = dermatologists' weights mapped to leaves and renormalised (T2).
    Kept iff ≥ 0.5 of the weight maps to leaves; `leaf` = the heaviest leaf; `consensus` = that leaf holds ≥ 0.5 of the original weight."""
    root = RAW / "scin"
    cases = pd.read_csv(root / "scin_cases.csv").merge(pd.read_csv(root / "scin_labels.csv"), on="case_id")
    rows = []
    for r in cases.itertuples(index=False):
        w = r.weighted_skin_condition_label
        if not isinstance(w, str) or w in ("", "{}"):
            continue
        tot, soft = 0.0, {}
        for k, v in ast.literal_eval(w).items():
            l = leaf_of(k, "other_skin"); tot += v
            soft[l] = soft.get(l, 0.0) + v
        held = soft.pop(HELD, 0.0); soft.pop(EXCLUDE, 0.0)
        mass = sum(soft.values())
        if held >= 0.5 * tot:
            soft, leaf, cons = {HELD: 1.0}, HELD, True
        elif held > 0 or mass < 0.5 * tot or mass <= 0:
            continue
        else:
            soft = {k: v / mass for k, v in soft.items()}
            leaf = max(soft, key=soft.get); cons = soft[leaf] * mass / tot >= 0.5
        f = r.dermatologist_fitzpatrick_skin_type_label_1
        if not isinstance(f, str):
            f = r.fitzpatrick_skin_type if isinstance(r.fitzpatrick_skin_type, str) else ""
        tone = {"FST1": "fitz_1_2", "FST2": "fitz_1_2", "FST3": "fitz_3_4", "FST4": "fitz_3_4", "FST5": "fitz_5_6", "FST6": "fitz_5_6"}.get(f, "unknown")
        for k in ("image_1_path", "image_2_path", "image_3_path"):
            ip = getattr(r, k)
            p = root / "images" / Path(ip).name if isinstance(ip, str) else None
            if p is None or not p.exists() or p.stat().st_size == 0:
                continue
            rows.append({"path": str(p), "source": "scin", "source_label": leaf, "group_id": f"scin:{r.case_id}", "leaf": leaf, "soft": json.dumps(soft),
                         "tone": tone, "fst": f, "consensus": cons})
    return rows


def dermacon_rows() -> list[dict]:
    d = pd.read_csv(RAW / "dermacon_in" / "Skin_Metadata.csv")
    files = {p.name: p for p in (RAW / "dermacon_in" / "img1024").glob("*.jpg")}
    rows = []
    for r in d.itertuples():
        p = files.get(r.Image_name)
        if p is None:
            continue
        leaf = leaf_of(r.Disease_label if isinstance(r.Disease_label, str) else "NA", "other_skin")
        if str(r.Quality).startswith("No,"):
            leaf = EXCLUDE
        if "look normal" in str(r.Quality):
            leaf = "normal_skin"
        # DT3: certainty 4–5 → hard label; ≤ 3 → 0.7 on the leaf, the rest spread over its group
        soft = {leaf: 1.0}
        if r.Confidence <= 3 and leaf in GROUP_OF and len(GROUPS[GROUP_OF[leaf]]) > 1:
            g = [l for l in GROUPS[GROUP_OF[leaf]] if l != leaf]
            soft = {leaf: 0.7, **{l: 0.3 / len(g) for l in g}}
        f = str(r.Fitzpatrick).replace(" ", "")
        rows.append({"path": str(p), "source": "dermacon_in", "source_label": r.Disease_label, "group_id": f"dermacon_in:{r.Subject_ID}", "leaf": leaf,
                     "soft": json.dumps(soft), "tone": {"1": "fitz_1_2", "2": "fitz_1_2", "3": "fitz_3_4", "4": "fitz_3_4", "5": "fitz_5_6", "6": "fitz_5_6"}.get(f[-1:], "unknown"),
                     "fst": f, "monk": r.Monk_skin_tone, "sub_class": r.Sub_class, "body_part": r.Body_part, "consensus": r.Confidence >= 4})
    return rows


def fitz_rows() -> list[dict]:
    root = RAW / "fitzpatrick17k"
    f = pd.read_csv(next(root.rglob("fitzpatrick17k.csv")))
    files = {p.stem: p for p in root.rglob("*.jpg")}
    rows = []
    for r in f.itertuples():
        p = files.get(r.md5hash)
        if p is None or (isinstance(r.qc, str) and r.qc.startswith(("3", "5"))):     # qc 3 = wrongly labelled, 5 = "other"/unusable
            continue
        s = int(r.fitzpatrick_scale)
        leaf = leaf_of(r.label, "other_skin")
        rows.append({"path": str(p), "source": "fitzpatrick17k", "source_label": r.label, "group_id": f"fitzpatrick17k:{r.md5hash}", "leaf": leaf,
                     "soft": one_hot(leaf), "tone": {1: "fitz_1_2", 2: "fitz_1_2", 3: "fitz_3_4", 4: "fitz_3_4", 5: "fitz_5_6", 6: "fitz_5_6"}.get(s, "unknown"),
                     "fst": f"FST{s}" if s > 0 else ""})
    return rows


def dermnet_rows() -> list[dict]:
    rows = []
    for p in (RAW / "dermnet").rglob("*"):
        if p.suffix.lower() in EXT:
            slug = slug_of(p.name)
            leaf = leaf_of(slug) or EXCLUDE      # folder names are mixed categories: slug or nothing
            rows.append({"path": str(p), "source": "dermnet", "source_label": p.parent.name, "group_id": f"dermnet:{p.stem}", "leaf": leaf, "soft": one_hot(leaf), "tone": "unknown"})
    return rows


def atlas_rows() -> list[dict]:
    rows = []
    for p in (RAW / "atlas31").rglob("*"):
        if p.suffix.lower() in EXT:
            leaf = leaf_of(p.parent.name) or ("other_skin" if p.parent.name else EXCLUDE)
            rows.append({"path": str(p), "source": "atlas31", "source_label": p.parent.name, "group_id": f"atlas31:{p.stem}", "leaf": leaf, "soft": one_hot(leaf), "tone": "unknown"})
    return rows


def msld_rows() -> list[dict]:
    """Originals only (the augmented folders are derived copies). Healthy → normal_skin."""
    rows = []
    for p in (RAW / "msldv2").rglob("*"):
        if p.suffix.lower() in EXT and "aug" not in str(p.parent).lower():
            lab = p.parent.name
            leaf = {"HFMD": "hand_foot_mouth", "Healthy": "normal_skin", "Chickenpox": "varicella", "Measles": "viral_exanthem"}.get(lab, leaf_of(lab) or "other_skin")
            rows.append({"path": str(p), "source": "msldv2", "source_label": lab, "group_id": f"msldv2:{p.stem.split('_')[0]}_{p.stem.split('_')[1] if '_' in p.stem else ''}",
                         "leaf": leaf, "soft": one_hot(leaf), "tone": "unknown"})
    return rows


ISIC_KEEP = {"MILK study team", "Hospital Italiano de Buenos Aires"}


def isic_leaf(m: dict) -> str:
    """Biopsy-led lesion archive. Malignant → suspicious; actinic keratosis (Indeterminate) → suspicious as everywhere else; named benign growths → benign_lesion; anything vague → EXCLUDE."""
    d1, d2, d3 = m.get("diagnosis_1"), m.get("diagnosis_2") or "", m.get("diagnosis_3") or ""
    if d1 == "Malignant": return "suspicious_lesion"
    if d1 == "Indeterminate": return "suspicious_lesion" if "keratosis" in d3.lower() else EXCLUDE
    if d1 == "Benign" and d3 and "nflammatory" not in d2 and "xogenous" not in d2 and d3 not in ("Scar", "Mastocytosis", "Supernumerary nipple", "Juvenile xanthogranuloma"): return "benign_lesion"
    return EXCLUDE


def isic_rows() -> list[dict]:
    """MILK10k + Buenos Aires only. The MSKCC subset is left out on purpose: all 376 Fitzpatrick V–VI photos in it are benign and none malignant, so a model would learn
    "dark skin = harmless"; the 100 "Anonymous" photos are all malignant. Both outcomes must come from the same source."""
    rows = []
    for l in (RAW / "isic_clinical" / "meta.jsonl").read_text().splitlines():
        r = json.loads(l); m = r["metadata"]["clinical"]; p = RAW / "isic_clinical" / "img" / f"{r['isic_id']}.jpg"
        if r["attribution"] not in ISIC_KEEP or not p.exists(): continue
        f = m.get("fitzpatrick_skin_type"); leaf = isic_leaf(m); g = m.get("patient_id") or m.get("lesion_id") or r["isic_id"]
        rows.append({"path": str(p), "source": "isic_clinical", "source_label": str(m.get("diagnosis_3") or m.get("diagnosis_1")), "group_id": f"isic_clinical:{g}", "leaf": leaf, "soft": one_hot(leaf),
                     "tone": {"I": "fitz_1_2", "II": "fitz_1_2", "III": "fitz_3_4", "IV": "fitz_3_4", "V": "fitz_5_6", "VI": "fitz_5_6"}.get(f, "unknown"), "fst": f"FST{f}" if f else ""})
    return rows


def sd198_rows() -> list[dict]:
    rows = []
    for p in (RAW / "sd198").rglob("*"):
        if p.suffix.lower() in EXT:
            n = p.parent.name.replace("_", " "); leaf = leaf_of(n, "other_skin"); rows.append({"path": str(p), "source": "sd198", "source_label": n, "group_id": f"sd198:{p.stem}", "leaf": leaf, "soft": one_hot(leaf), "tone": "unknown"})
    return rows


def passion_rows() -> list[dict]:
    from ml.data.passion import rows
    return rows()


NEW = {"passion": passion_rows, "isic_clinical": isic_rows, "sd198": sd198_rows, "scin": scin_rows, "dermacon_in": dermacon_rows, "fitzpatrick17k": fitz_rows, "dermnet": dermnet_rows, "atlas31": atlas_rows, "msldv2": msld_rows}


def enumerate_():
    V4.mkdir(parents=True, exist_ok=True); REP.mkdir(parents=True, exist_ok=True)
    rows = old_rows(); print("old", len(rows))
    for k, fn in NEW.items():
        if not (RAW / k / ".done").exists() and k != "scin":       # not downloaded yet: joins training on the next run (eval sets stay frozen)
            print(k, "NOT AVAILABLE YET"); continue
        x = fn(); print(k, len(x), flush=True); rows += x
        assert x, f"{k}: no images found"
    df = pd.DataFrame(rows)
    df["licence"] = df.source.map(LIC); df["phone_photo"] = df.source.isin(PHONE); df["tone"] = df.tone.fillna("unknown")
    assert df.licence.notna().all() and df.group_id.notna().all() and df.leaf.notna().all()     # DT1 / DT2
    tab = df.groupby(["source", "source_label", "leaf"]).size().reset_index(name="n")
    tab.to_csv(REP / "label_map_v3.csv", index=False)
    df = df[df.leaf != EXCLUDE]
    df.to_csv(V4 / "labeled.csv", index=False)
    print(df.groupby(["leaf", "source"]).size().unstack(fill_value=0).to_string())


def normalize(workers: int = 6):
    from ml.data.normalize import process
    df = pd.read_csv(V4 / "labeled.csv", low_memory=False)
    known = {}
    for f in (PROCESSED / "manifest.csv", V4 / "manifest.csv"):
        if f.exists():
            o = pd.read_csv(f, usecols=["path", "img", "sha1", "phash", "dhash", "phash_dih", "w", "h"], low_memory=False)
            known.update({r["path"]: r for r in o.to_dict("records") if (REPO / r["img"]).exists()})
    todo = [p for p in df.path if p not in known]
    print("reuse", len(df) - len(todo), "process", len(todo), flush=True)
    bad = 0
    with ProcessPoolExecutor(workers) as ex:
        for k, r in enumerate(ex.map(process, [{"path": p} for p in todo], chunksize=16)):
            if r.get("error"):
                bad += 1
            else:
                known[r["path"]] = r
            if k % 5000 == 0:
                print(f"  {k}/{len(todo)}", flush=True)
    for c in ["img", "sha1", "phash", "dhash", "phash_dih", "w", "h"]:
        df[c] = [known[p][c] if p in known else None for p in df.path]
    df = df[df.img.notna()]
    df["label"] = df.leaf                              # embed_dedupe counts cross-label pairs on this column
    df.to_csv(V4 / "manifest.csv", index=False)
    print("ok", len(df), "unreadable", bad)


def dedupe():
    import ml.data.embed_dedupe as ed
    ed.PROCESSED, ed.EMB, ed.REPORTS = V4, V4 / "emb_dinov2s.npy", REP     # embedding / ORB / pair caches stay shared (keyed by sha1)
    ed.embed(); ed.pairs(workers=6)


def split():
    from sklearn.model_selection import StratifiedGroupKFold
    from ml.data.dedupe import UF, dup_clusters
    df = pd.read_csv(V4 / "manifest.csv", low_memory=False)
    cp, pp = np.load(V4 / "copy_pairs.npy"), np.load(V4 / "phash_pairs.npy")
    df["dup"] = dup_clusters(df, cp, pp)
    uf = UF(len(df))
    for keys in (df.dup, df.group_id.where(df.source.isin(["pad_ufes20", "skindisnet", "scin", "dermacon_in", "isic_clinical", "passion"]))):
        for _, idx in df.groupby(keys).indices.items():
            for k in idx[1:]:
                uf.union(int(idx[0]), int(k))
    df["group"] = uf.roots()
    OUT.mkdir(parents=True, exist_ok=True)
    frozen = OUT / "frozen_eval.csv"
    if not frozen.exists():
        ev = {}
        for s, name in (("val", "val"), ("test", "test"), ("external_test", "external_bd")):
            for i in pd.read_csv(SPLITS / f"{s}.csv", usecols=["img"]).img:
                ev[i] = name
        def pick(sub, strat, names, n):
            f = StratifiedGroupKFold(n, shuffle=True, random_state=SEED)
            for k, (_, te) in enumerate(f.split(sub, strat, sub.group_id)):
                if k < len(names):
                    for i in sub.img.values[te]:
                        ev.setdefault(i, names[k])
        d = df[df.source == "dermacon_in"]
        pick(d, d.sub_class.fillna("NA"), ["india_val", "india_test"], 7)                     # 1/7 = 14.3 % per fold ≈ 15 %
        f = df[(df.source == "fitzpatrick17k") & (df.leaf != HELD)].assign(group_id=lambda x: x.group)
        pick(f, f.leaf, ["fitz_val", "fitz_test"], 10)
        pd.Series(ev).rename_axis("img").rename("split").to_csv(frozen)
    ev = pd.read_csv(frozen).set_index("img").split.to_dict()
    if "isic_val" not in set(ev.values()) and (df.source == "isic_clinical").any():          # new source: its own 15/15 % patient/lesion split, appended; nothing already frozen moves
        d = df[(df.source == "isic_clinical") & ~df.img.isin(ev)]; f = StratifiedGroupKFold(7, shuffle=True, random_state=SEED)
        for k, (_, te) in enumerate(f.split(d, d.leaf, d.group)):
            for i in d.img.values[te] if k < 2 else []: ev[i] = ("isic_val", "isic_test")[k]
        pd.Series(ev).rename_axis("img").rename("split").to_csv(frozen)
    if "passion_val" not in set(ev.values()) and (df.source == "passion").any():           # V7-P-split: by subject from the frozen subject file, appended; nothing already frozen moves
        from ml.data.passion import subjects
        sp = subjects().set_index("subject_id").split; d = df[(df.source == "passion") & ~df.img.isin(ev)]
        for i, g in zip(d.img, d.group_id):
            s = sp[g.split(":", 1)[1]]
            if s != "train": ev[i] = s
        pd.Series(ev).rename_axis("img").rename("split").to_csv(frozen)
    df["split"] = df.img.map(ev)
    df.loc[df.leaf == HELD, "split"] = "openset"
    n0 = len(df)
    # D-leak: a training image sharing a copy cluster OR patient/case group with any eval image leaves training (never the reverse)
    bad_groups = set(df.loc[df.split.notna(), "group"])
    df["split"] = df.split.where(df.split.notna(), df.group.map(lambda g: "drop_leak" if g in bad_groups else "train"))
    # copies: one image per cluster per split (largest), conflicting leaves inside a training cluster → dropped as label noise
    tr = df.split == "train"
    nleaf = df[tr].groupby("dup").leaf.transform("nunique")
    df.loc[nleaf[nleaf > 1].index, "split"] = "drop_conflict"
    df.loc[(df.split == "train") & df.old_drop.fillna(False).astype(bool), "split"] = "drop_conflict"
    df["px"] = df.w * df.h
    df = df.sort_values(["split", "px", "img"], ascending=[True, False, True], kind="mergesort")
    dupe = df[df.split != "drop"].duplicated(["split", "dup"])
    keep = df[~dupe].copy()
    # eval sets must not share copies with each other either: the first in this order keeps the image
    order = ["india_test", "india_val", "external_bd", "test", "val", "fitz_test", "fitz_val", "isic_test", "isic_val", "passion_test", "passion_val", "openset"]
    seen: set = set(); cross = 0
    for s in order:
        m = keep.split == s
        hit = m & keep.group.isin(seen)
        cross += int(hit.sum()); keep.loc[hit, "split"] = "drop_cross_eval"
        seen |= set(keep.loc[m, "group"])
    # D-leaf
    use = keep[keep.split.isin(["train", "val", "india_val", "fitz_val"])]
    cnt, ph = use.leaf.value_counts(), use[use.phone_photo].leaf.value_counts(); sc = use.groupby("leaf").source.value_counts()
    nsrc = {l: int((sc[l] >= 20).sum()) if l in cnt else 0 for l in all_leaves()}
    # D-leaf, or V5-wide: ≥ 300 distinct images from ≥ 3 sources with ≥ 20 each (look-independent evidence instead of phone photos); leprosy by exception (docs/rules.md)
    ship = {l: l for l in all_leaves() if l in ALWAYS_SHIP or (cnt.get(l, 0) >= MIN_LEAF and (ph.get(l, 0) >= MIN_PHONE or nsrc[l] >= 3)) or (l == "leprosy" and cnt.get(l, 0) >= MIN_LEAF)}
    ship["other_skin"] = "other_skin"
    final = {}
    for l in all_leaves():
        g = GROUP_OF[l]
        if l in ship:
            final[l] = l
        elif len(GROUPS[g]) == 1 and g == "normal" and cnt.get(l, 0) >= MIN_LEAF:
            final[l] = l
        else:
            final[l] = f"other_{g}" if any(x in ship for x in GROUPS[g]) and g != "other" else "other_skin"
    fold_n = {}
    for l, t in final.items():
        if t.startswith("other_"):
            fold_n[t] = fold_n.get(t, 0) + int(cnt.get(l, 0))
    for l, t in list(final.items()):                     # a tiny "other_<group>" bucket cannot be learnt either
        if t.startswith("other_") and t != "other_skin" and fold_n[t] < 100:
            final[l] = "other_skin"
    keep_cls = OUT / "classes.json"                          # SKINNOVA_KEEP_CLASSES=1: same class list as the champion (ladder compares like with like; teachers stay usable)
    if os.environ.get("SKINNOVA_KEEP_CLASSES") and keep_cls.exists():
        final = {**json.loads(keep_cls.read_text())["leaf_to_class"]}; assert set(final) == set(all_leaves())
    classes = sorted(set(final.values()), key=lambda c: (list(GROUPS).index(GROUP_OF.get(c, c.replace("other_", "") if c != "other_skin" else "other")), c))
    grp = {c: GROUP_OF.get(c, c.replace("other_", "")) for c in classes}; grp["other_skin"] = "other"
    old = {c: OLD.get(c, "other") for c in classes}
    keep["cls"] = keep.leaf.map(final)
    def mp(s):
        o: dict = {}
        for k, v in json.loads(s).items():
            t = final.get(k, "other_skin"); o[t] = round(o.get(t, 0) + v, 5)
        return json.dumps(o)
    m = keep.split != "openset"
    keep.loc[m, "soft"] = keep.loc[m, "soft"].map(mp)
    assert (keep.loc[m, "soft"].map(lambda s: abs(sum(json.loads(s).values()) - 1) < 1e-3)).all()     # DT3
    # old-taxonomy truth for CV-cmp
    keep["old_label"] = [OLD.get(l, "other") if l not in NO_OLD else "" for l in keep.leaf]
    # D-leak verification on the written files (hard fail)
    tg = set(keep[keep.split == "train"].group); eg = set(keep[keep.split.isin(order)].group)
    assert not tg & eg, "LEAK: train and eval share a copy/patient group"
    assert (keep[keep.split.isin(order)].groupby("group").split.nunique() <= 1).all(), "LEAK between eval sets"
    cols = ["img", "cls", "leaf", "soft", "old_label", "source", "source_label", "group", "group_id", "licence", "phone_photo", "tone", "fst", "monk", "sub_class",
            "body_part", "consensus", "path", "sha1"]
    for s in ["train"] + order:
        keep.loc[keep.split == s, cols].sort_values("img").to_csv(OUT / f"{s}.csv", index=False)
    # every class → its place in the champion's list, so a wider model is compared on the champion's own classes (ladder)
    champ = REP / "classes_v4b0.json"
    to = {}
    if champ.exists():
        cj = json.loads(champ.read_text()); pl = {l: cj["leaf_to_class"].get(l, "other_skin") for l in all_leaves()}
        for c in classes:
            ls = [l for l, t in final.items() if t == c]; par = {pl[l] for l in ls}; big = max(par, key=lambda q: sum(int(cnt.get(l, 0)) for l in ls if pl[l] == q)) if par else "other_skin"; to[c] = big
    (OUT / "classes.json").write_text(json.dumps({"classes": classes, "group": grp, "old": old, "leaf_to_class": final, "to_champion": to}, indent=1))
    iv = keep[keep.split == "india_val"]
    named = {c for c in classes if not c.startswith("other_")}
    rep = {**report_meta(), "n_before": n0, "split_n": keep.split.value_counts().to_dict(), "classes": classes, "folded": {k: v for k, v in final.items() if k != v},
           "leaf_counts": {l: [int(cnt.get(l, 0)), int(ph.get(l, 0)), nsrc[l]] for l in all_leaves()}, "cross_eval_dropped": cross,
           "train_by_source": keep[keep.split == "train"].source.value_counts().to_dict(),
           "train_by_class": keep[keep.split == "train"].cls.value_counts().to_dict(),
           "train_phone_share": float(keep[keep.split == "train"].phone_photo.mean()),
           "DT4_coverage_india_val": float(iv.cls.isin(named).mean()), "D_leak": "PASS (asserted)"}
    (REP / "data_v4.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    for st in sys.argv[1:]:
        {"enumerate": enumerate_, "normalize": normalize, "dedupe": dedupe, "split": split}[st]()
