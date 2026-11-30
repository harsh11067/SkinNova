"""DermaCon-IN's own 8 main classes from our 35 conditions on india_val: P(main) = sum over conditions of P(condition) · share of that main class in DermaCon-IN TRAIN. Validation only; the paper's split differs, so not comparable 1:1.
.venv/bin/python -m ml.eval.groups8 -> reports/v6/groups8.json"""
import json
from pathlib import Path
import numpy as np, pandas as pd
from ml.eval.scorecard import ci
R = Path(__file__).resolve().parents[2]
def main():
    cc = json.loads((R / "reports/v4/classes_v4b0.json").read_text()); C = cc["classes"]; to = json.loads((R / "data/splits/v4/classes.json").read_text())["to_champion"]
    m = pd.read_csv(R / "data/raw/dermacon_in/Skin_Metadata.csv"); m["stem"] = m.Image_name.str.rsplit(".", n=1).str[0]; m = m.set_index("stem"); st = lambda p: [x.split("/")[-1].rsplit(".", 1)[0] for x in p]
    tr = pd.read_csv(R / "data/splits/v4/train.csv", low_memory=False); tr = tr[tr.source == "dermacon_in"]; T = pd.crosstab(tr.cls.map(to).values, m.Main_class[st(tr.path)].values, normalize="index").reindex(C).fillna(1 / 8)
    a = pd.read_csv(R / "data/processed/v5/preds/v4b0/india_val.csv", low_memory=False).set_index("img"); iv = pd.read_csv(R / "data/splits/v4/india_val.csv", low_memory=False).set_index("img").loc[a.index]; y = m.Main_class[st(iv.path)].values; case = pd.factorize(a.case_id)[0]
    q = a[[f"p_{c}" for c in C]].values @ T.values; o = np.array(T.columns)[np.argsort(-q, 1)]; out = {"n": len(y), "patients": int(case.max() + 1), "majority": float(pd.Series(y).value_counts(normalize=True).iloc[0])}
    for k in (1, 2, 3): out[f"top{k}"] = ci((o[:, :k] == y[:, None]).any(1).astype(float), case)
    (R / "reports/v6").mkdir(exist_ok=True); (R / "reports/v6/groups8.json").write_text(json.dumps(out, indent=1)); print(json.dumps(out))
if __name__ == "__main__": main()
