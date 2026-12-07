"""V7-FINAL: join the Kaggle prediction parts of one phone file into the single npz that `big_judge import-kaggle` takes
(img_<set>, P_<set> for whole sets in split order), and compare Kaggle with any local partial predictions of the same file.

  .venv/bin/python -m ml.eval.kaggle_parts merge --out <all.npz> --sha <int8 sha256> <part.npz> [<part.npz> ...]
  .venv/bin/python -m ml.eval.kaggle_parts compare --kaggle <all.npz> --local <model>_<set>.npz --set val
Each part's json (same name, .json) must name the same int8 sha256. A set split across parts must join without gap or overlap.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np


def merge(parts: list[dict], split: dict[str, list[str]]) -> dict[str, np.ndarray]:
    """parts: dicts with img_<s>, P_<s>, start_<s>. Returns whole sets only; a set that does not cover its split exactly is an error."""
    pieces: dict[str, list[tuple[int, np.ndarray, np.ndarray]]] = {}
    for q in parts:
        for k in q:
            if k.startswith("img_"):
                s = k[4:]; pieces.setdefault(s, []).append((int(q[f"start_{s}"]), np.asarray(q[k]).astype(str), np.asarray(q[f"P_{s}"], np.float32)))
    out = {}
    for s, ps in pieces.items():
        ps.sort(key=lambda t: t[0]); want = split[s]; at = 0
        for a, im, P in ps:
            if a != at: raise ValueError(f"{s}: part starts at {a}, expected {at} (gap or overlap)")
            if len(im) != len(P): raise ValueError(f"{s}: {len(im)} names, {len(P)} rows")
            at += len(im)
        img = np.concatenate([t[1] for t in ps]); P = np.concatenate([t[2] for t in ps])
        if img.tolist() != want: raise ValueError(f"{s}: {len(img)} of {len(want)} photos, or another order")
        out[f"img_{s}"], out[f"P_{s}"] = img, P
    return out


def compare(kaggle_img, kaggle_P, local_img, local_P) -> dict:
    """The same int8 file on two machines: rows of the local (possibly partial) file against Kaggle's."""
    k = {x: i for i, x in enumerate(np.asarray(kaggle_img).astype(str))}; idx = [k[x] for x in np.asarray(local_img).astype(str)]
    d = np.abs(np.asarray(kaggle_P, np.float64)[idx] - np.asarray(local_P, np.float64)); a, b = np.asarray(kaggle_P)[idx].argmax(1), np.asarray(local_P).argmax(1)
    return {"n": len(idx), "max_abs_dp": float(d.max()) if len(idx) else None, "top1_same": int((a == b).sum())}


def main(argv=None):
    import pandas as pd
    from ml.eval.big_judge import D
    a = argparse.ArgumentParser(); s = a.add_subparsers(dest="cmd", required=True)
    m = s.add_parser("merge"); m.add_argument("--out", required=True); m.add_argument("--sha", required=True); m.add_argument("parts", nargs="+")
    c = s.add_parser("compare"); c.add_argument("--kaggle", required=True); c.add_argument("--local", required=True); c.add_argument("--set", required=True)
    a = a.parse_args(argv)
    if a.cmd == "merge":
        parts = []
        for p in a.parts:
            j = json.loads(Path(p).with_suffix(".json").read_text())
            if j["int8_sha256"] != a.sha: sys.exit(f"{p}: made with another file ({j['int8_sha256'][:12]})")
            z = np.load(p, allow_pickle=False); parts.append({k: z[k] for k in z.files})
        sets = {k[4:] for q in parts for k in q if k.startswith("img_")}
        split = {x: pd.read_csv(D / f"data/splits/v4/{x}.csv", usecols=["img"]).img.astype(str).tolist() for x in sets}
        o = merge(parts, split); np.savez(a.out, **o); print("MERGED", {k[4:]: len(v) for k, v in o.items() if k.startswith("img_")})
    else:
        k = np.load(a.kaggle, allow_pickle=False); l = np.load(a.local, allow_pickle=False)
        print(json.dumps({"set": a.set, **compare(k[f"img_{a.set}"], k[f"P_{a.set}"], l["img"], l["P"])}))


if __name__ == "__main__":
    main()
