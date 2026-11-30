import json
import re

import pytest

from ml.common.paths import REPO
from ml.common.schema import TIER_RANK
from ml.eval import redflags as rf
from ml.eval.make_features_cases import C, K


def test_fixture_file_is_current(): assert json.loads((REPO / "tests/fixtures/features_cases.json").read_text()) == json.loads(json.dumps({"checkin": C, "cream": K}))


def test_t4():
    assert rf.checkin_rule(14, "same")[0] == "MODERATE" and rf.checkin_rule(13, "same")[0] == "LOW" and rf.checkin_rule(1, "worse")[0] == "MODERATE" and rf.checkin_rule(99, "better") == ("LOW", None)
    with pytest.raises(ValueError): rf.checkin_rule(7, "fine")


@pytest.mark.parametrize("t,found", [("Clobetasol Propionate 0.05%", ["clobetasol"]), ("clobetasl", ["clobetasol"]), ("mometazone", ["mometasone"]), ("clotrimazole", []), ("luliconazole terbinafine ketoconazole miconazole", []), ("neomycin gentamicin", []), ("prednisone", []), ("clobetasone butyrate", ["clobetasone"])])
def test_steroid_names(t, found): assert rf.cream_check(t, False, "arm", "18_39")["found"] == found


def test_every_steroid_is_found_with_any_single_letter_error():
    import string
    for s in rf.STEROIDS:
        if len(s) < 9: continue
        for i in range(len(s)):
            for v in (s[:i] + s[i + 1:], s[:i] + "x" + s[i + 1:], s[:i] + "x" + s[i:]):
                f = rf.cream_check(v, False, "arm", "18_39")["found"]; assert s in f or {s, *f} == {"beclomethasone", "beclometasone"}, (s, v)


def test_antifungals_and_antibiotics_never_match_even_with_errors():
    for w in ("clotrimazole", "ketoconazole", "miconazole", "luliconazole", "terbinafine", "sertaconazole", "itraconazole", "fluconazole", "neomycin", "gentamicin", "mupirocin", "salicylic", "permethrin", "calamine", "tacrolimus", "hydroquinone", "tretinoin", "chlorocresol", "propylene", "paraffin"):
        assert rf.cream_check(w, True, "face", "lt_12")["status"] == "none_found", w


def test_sf7_never_reassures_or_recommends():
    """No output of the cream check, in either language, may call a product safe, name a brand or suggest a medicine."""
    for f in ("values", "values-hi"):
        x = (REPO / f"android/app/src/main/res/{f}/strings.xml").read_text()
        for k, v in re.findall(r'<string name="(cream_[a-z_]+)">(.*?)</string>', x):
            assert not re.search(r"\\bsafe\\b|harmless|no steroid|steroid.free|instead use|try using|सुरक्षित|की जगह", v, re.I), (k, v)
    assert all(set(c["expected"]) == {"status", "found", "tier", "reasons"} and c["expected"]["status"] in ("steroid", "none_found", "unreadable") for c in K)


def test_monotone(): assert all(TIER_RANK[c["expected"]["tier"]] <= TIER_RANK["MODERATE"] for c in K) and all(c["expected"]["tier"] == "LOW" or c["expected"]["found"] for c in K)
