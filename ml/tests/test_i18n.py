import re

import pytest

from ml.common.paths import REPO
from ml.i18n.build_kn import RES, check, keys, ph


def test_kannada_is_complete_and_placeholders_match(): assert not any(check().values()), {k: v[:5] for k, v in check().items() if v}


@pytest.mark.parametrize("lang", ["hi", "kn"])
def test_every_language_has_every_key_and_the_same_placeholders(lang):
    """FT5: 0 missing keys. Also catches an English string that was changed (for example a number on the About page) and left behind in a translation."""
    en, x = keys(RES / "values/strings.xml"), keys(RES / f"values-{lang}/strings.xml"); assert set(en) == set(x); assert [k for k in en if ph(en[k]) != ph(x[k])] == []
    num = lambda s: sorted(set(re.findall(r"\d+", re.sub(r"%\d+\$", "", s)))); safety = [k for k in en if k.startswith(("rf_", "tier_adv", "care_call", "about_limits_body", "sf_"))]; assert {k: (num(en[k]), num(x[k])) for k in safety if num(en[k]) != num(x[k])} == {}


def test_shipped_file_is_the_generated_one():
    kn = keys(RES / "values-kn/strings.xml"); src = dict(l.split("=", 1) for f in sorted((REPO / "ml/i18n").glob("kn_*.txt")) for l in f.read_text().splitlines() if l.strip()); assert {k: v.replace("&amp;", "&") for k, v in kn.items()} == {k: v.replace("&amp;", "&") for k, v in src.items()}
