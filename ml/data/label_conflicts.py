"""Label conflicts without a tagger (rule ND-conflict): verified copies with different leaves; same patient + body part with different leaves.
  python -m ml.data.label_conflicts → reports/v5/label_conflicts.json (counts only; nothing is relabelled)"""
import json

import numpy as np
import pandas as pd

from ml.common.paths import PROCESSED, REPORTS, report_meta
from ml.data.taxonomy_v3 import GROUP_OF, HELD


def main():
    m = pd.read_csv(PROCESSED / "v4" / "manifest.csv", low_memory=False); P = np.unique(np.sort(np.concatenate([np.load(PROCESSED / "v4" / f"{k}_pairs.npy") for k in ("copy", "phash")]), 1), axis=0)
    leaf, src, sha = m.leaf.values, m.source.values, m.sha1.values; ident = [g.index.values for _, g in m.groupby("sha1") if len(g) > 1]
    same = np.array([(a[0], b) for a in ident for b in a[1:]]).reshape(-1, 2).astype(int); P = np.unique(np.sort(np.concatenate([P, same]), 1), axis=0)
    i, j = P.T; dif = leaf[i] != leaf[j]; grp = np.array([GROUP_OF.get(a, HELD) != GROUP_OF.get(b, HELD) for a, b in zip(leaf[i], leaf[j])]); top = {}
    for a, b, s, t in zip(leaf[i][dif], leaf[j][dif], src[i][dif], src[j][dif]):
        k = " / ".join(sorted((a, b))); top[k] = top.get(k, 0) + 1
    d = m[m.source == "dermacon_in"]; g = d.groupby(["group_id", "body_part"]).leaf.agg(["nunique", "size"]); g = g[g["size"] > 1]
    r = {"verified_copy_pairs": int(len(P)), "conflicting_pairs": int(dif.sum()), "different_group": int((dif & grp).sum()), "cross_source_pairs": int((src[i] != src[j]).sum()), "cross_source_conflicts": int((dif & (src[i] != src[j])).sum()),
         "most_common": dict(sorted(top.items(), key=lambda t: -t[1])[:12]), "by_source_pair": {" + ".join(k): int(v) for k, v in pd.Series([tuple(sorted(x)) for x in zip(src[i][dif], src[j][dif])]).value_counts().head(10).items()},
         "images_in_a_conflict": int(len(np.unique(P[dif]))), "dermacon_same_patient_same_body_part": {"multi_photo": int(len(g)), "different_leaf": int((g["nunique"] > 1).sum())}}
    (REPORTS / "v5" / "label_conflicts.json").write_text(json.dumps({**report_meta(), "rule": "ND-conflict", **r}, indent=1)); print(json.dumps(r, indent=1))


if __name__ == "__main__":
    main()
