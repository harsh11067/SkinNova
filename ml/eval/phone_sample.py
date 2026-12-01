"""200 Indian validation photos (fixed random sample, seed 3407) run by the large pair on the phone itself, against the PC's run of the same int8 files. Validation only.  .venv/bin/python -m ml.eval.phone_sample -> reports/v6/phone_sample.json"""
import json
from pathlib import Path
import numpy as np
R = Path(__file__).resolve().parents[2]; D = Path.home() / "skinnova-data/phone_sample"
def main():
    J = json.loads((D / "sample.json").read_text()); C = J["classes"]; L = [l.strip().split(",") for l in (D / "big_sample.csv").read_text().splitlines()]; rows = J["rows"]; assert [l[0] for l in L] == [r["file"] for r in rows], "another order or incomplete"
    Q, P = np.array([[float(v) for v in l[1:]] for l in L]), np.array([r["p"] for r in rows]); y = np.array([C.index(r["y"]) for r in rows]); tone = np.array([r["tone"] for r in rows]); assert np.allclose(Q.sum(1), 1, atol=1e-3); h = lambda p, k: (np.argsort(-p, 1)[:, :k] == y[:, None]).any(1); s = C.index("suspicious_lesion"); a, b = h(P, 3), h(Q, 3)
    out = {"n": len(y), "pc": {"top1": float(h(P, 1).mean()), "top3": float(a.mean())}, "phone": {"top1": float(h(Q, 1).mean()), "top3": float(b.mean())}, "same_top1": float((P.argmax(1) == Q.argmax(1)).mean()), "same_top3_set": float(np.mean([set(np.argsort(-p)[:3]) == set(np.argsort(-q)[:3]) for p, q in zip(P, Q)])), "top3_lost_on_phone": int((a & ~b).sum()), "top3_won_on_phone": int((~a & b).sum()), "mean_abs_dp": float(np.abs(P - Q).mean()), "max_abs_dp": float(np.abs(P - Q).max()), "suspicious_flag_differs": int(((P[:, s] >= .15) != (Q[:, s] >= .15)).sum()), "top3_by_tone": {t: {"n": int((tone == t).sum()), "pc": float(a[tone == t].mean()), "phone": float(b[tone == t].mean())} for t in sorted(set(tone)) if (tone == t).sum() >= 20}}
    (R / "reports/v6/phone_sample.json").write_text(json.dumps(out, indent=1)); print(json.dumps(out))
if __name__ == "__main__": main()
