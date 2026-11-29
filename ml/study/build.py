"""E3 reading set (rule ND-e3). Local only: patient photos are never published.
  python -m ml.study.build preds.csv out_dir --n 20 [--main --thresholds …]
Writes out_dir/reader.html + img/ (given to readers: photos, body part, SkinNova's output) and out_dir/../<name>_key.csv (truth: stays with the analyst, never in the page).
Cases are drawn by label, tone and action only. Whether SkinNova is right is not looked at, so wrong answers appear at their natural rate."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ml.study.actions import FILE, approved, dermacon_facts, load, reference

HERE = Path(__file__).parent


def draw(d: pd.DataFrame, n: int, seed: int, allow_short: bool = False, share=(("urgent", .20), ("soon", .25), ("routine", .30), ("home", .25))) -> pd.DataFrame:
    """One photo per patient; inside each action, labels and tones take turns so that tinea does not fill the set. Never reads a p_ column."""
    a, _ = load(); d = d[[c for c in d if not c.startswith("p_")]].copy(); miss = sorted(set(d.y) - set(a))
    if miss: raise ValueError(f"no action for {miss}")
    col = lambda n: d[n] if n in d else pd.Series("", index=d.index)
    ref = [reference(y, dermacon_facts(g, b, t), a) for y, g, b, t in zip(d.y, col("age"), col("body_part"), col("descriptors"))]; d["action"] = [r["action"] for r in ref]; d["ref"] = [json.dumps(r) for r in ref]
    d = d.sample(frac=1, random_state=seed); used, out = set(), []
    for k, s in share:
        want = int(round(n * s)); g = d[d.action == k]; q = {c: list(x.index) for c, x in g.groupby(["y", "tone"], sort=True)}; order = list(q); np.random.default_rng(seed).shuffle(order); got = 0
        while got < want and any(q.values()):
            for c in order:
                while q[tuple(c)]:
                    i = q[tuple(c)].pop(0)
                    if d.case_id[i] not in used:
                        used.add(d.case_id[i]); out.append(i); got += 1; break
                if got >= want: break
        if got < want and not allow_short: raise ValueError(f"only {got} of {want} '{k}' patients available")
    return d.loc[out]


def screen(row, classes, group):
    """What the aided reader sees: the app's shape, words instead of percentages."""
    p = np.array([row[f"p_{c}"] for c in classes]); t = np.argsort(-p, kind="stable")[:3]; w = lambda v: "higher" if v >= .5 else "possible" if v >= .2 else "less likely"
    return [{"name": classes[i].replace("_", " "), "group": group[classes[i]], "level": w(p[i])} for i in t]


def build(csv, out, n, seed, classes_json, repo, allow_short=False):
    from PIL import Image
    d = pd.read_csv(csv, low_memory=False); c = json.loads(Path(classes_json).read_text()); pick = draw(d, n, seed, allow_short); out = Path(out); (out / "img").mkdir(parents=True, exist_ok=True); cases, key = [], []
    for k, i in enumerate(np.random.default_rng(seed + 1).permutation(pick.index)):
        r = d.loc[i]; im = Image.open(r.img if str(r.img).startswith("/") else Path(repo) / r.img).convert("RGB"); im.thumbnail((1000, 1000)); im.save(out / "img" / f"c{k:03d}.jpg", quality=90)
        cases.append({"id": f"c{k:03d}", "body": str(r.get("body_part", "")), "ai": screen(r, c["classes"], c["group"])})
        a = pick.action[i]; top = [x["name"].replace(" ", "_") for x in cases[-1]["ai"]]; key.append({"id": f"c{k:03d}", "truth": r.y, "group": c["group"][r.y], "action": a, "auto_reference": pick.ref[i], "confirmed_action": "", "confirmed_by": "", "tone": r.tone, "ai_top1_right": top[0] == r.y, "ai_top3_right": r.y in top})
    names = [{"key": k, "name": k.replace("_", " ")} for k in c["classes"]]
    (out / "reader.html").write_text((HERE / "reader_template.html").read_text().replace("__CASES__", json.dumps(cases).replace("</", "<\\/")).replace("__NAMES__", json.dumps(names)).replace("__SET__", f"{out.name}-{seed}"))
    pd.DataFrame(key).to_csv(out.parent / f"{out.name}_key.csv", index=False); print(f"{len(cases)} cases → {out/'reader.html'}; key (analyst only) → {out.parent / (out.name + '_key.csv')}"); return cases, key


if __name__ == "__main__":
    from ml.common.paths import PROCESSED, REPO, SPLITS
    ap = argparse.ArgumentParser(); ap.add_argument("preds"); ap.add_argument("out"); ap.add_argument("--n", type=int, default=20); ap.add_argument("--seed", type=int, default=3407); a = ap.parse_args()
    if "india_val" not in a.preds and not approved(load(FILE)[1]): raise SystemExit("main study: the action table is not approved (approved_by, approved_on, sources_complete). Only the india_val pilot can be built.")
    if "ddi" in a.preds.lower(): raise SystemExit("DDI images may not be shown to readers: the Research Use Agreement forbids distribution without Stanford's written permission")
    c, k = build(a.preds, a.out, a.n, a.seed, SPLITS / "v4" / "classes.json", REPO, allow_short="india_val" in a.preds)      # pilot only (main sets stopped above unless approved)
    print("actions drawn", pd.Series([x["action"] for x in k]).value_counts().to_dict(), "of", a.n, "asked")
