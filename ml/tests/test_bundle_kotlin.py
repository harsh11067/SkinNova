"""The app's case bundles (written by the JVM test) are judged by the Python reader: format, consent, hashes, no photo metadata."""
import pytest

from ml.common.case_bundle import read, usable_for_training
from ml.common.paths import REPO

D = REPO / "android/app/build/bundle"
need = pytest.mark.skipif(not list(D.glob("*.zip")), reason="run the JVM tests first")


@need
@pytest.mark.parametrize("f,train,doctor", [("ok_care", False, None), ("ok_train", True, "Tinea corporis"), ("ok_nodoctor", False, None), ("ok_nophoto_classes", False, None)])
def test_python_reads_what_the_app_wrote(f, train, doctor):
    c, ph = read(D / f"{f}.zip"); assert usable_for_training(c) == train and (c.get("doctor_reply") or {}).get("diagnosis") == doctor and len(ph) == 1 and c["case_code"] == "SN-ABCD2345" and c["tier"] == "HIGH"
    assert "free_text" not in c["answers"] and (c.get("abstained") is True) == (f == "ok_nophoto_classes")
