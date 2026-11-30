"""Shared Python ≡ Kotlin fixtures for check-ins (T4) and the cream check. python -m ml.eval.make_features_cases → tests/fixtures/features_cases.json"""
import json

from ml.common.paths import REPO
from ml.eval.redflags import STEROIDS, checkin_rule, cream_check

C = [{"days": d, "answer": a, "expected": list(checkin_rule(d, a))} for d in (0, 1, 7, 13, 14, 15, 60) for a in ("better", "same", "worse")]
T = ["Clobetasol Propionate 0.05% w/w, Neomycin Sulphate", "Betamethasone valerate IP 0.1%", "clobetasl propionate", "clotrimazole 1% w/w", "Luliconazole cream IP 1%", "", "??", "Beclometasone dipropionate + Clotrimazole + Neomycin", "Mometasone Furoate", "hydrocortisne acetate",
     "Paraffin, water, glycerin", "BETA METHASONE", "Fluocinolone acetonide", "ketoconazole", "terbinafine hydrochloride", "Halobetasol", "desonide", "this cream contains a steroid", "dexamethasone and miconazole", "mometazone", "prednisone", "clobetasone butyrate"] + sorted(STEROIDS)
K = [{"text": t, "fungal": f, "site": s, "age": a, "expected": cream_check(t, f, s, a)} for t in T for f, s, a in ((False, "arm", "18_39"), (True, "arm", "18_39"), (False, "face", "40_59"), (False, "groin", "18_39"), (False, "arm", "lt_12"), (True, "groin", "lt_12"))]
if __name__ == "__main__":
    (REPO / "tests/fixtures/features_cases.json").write_text(json.dumps({"checkin": C, "cream": K}, indent=0)); print(len(C), len(K))
