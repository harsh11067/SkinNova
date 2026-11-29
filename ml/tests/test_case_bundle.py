import copy
import io
import zipfile

import pytest
from PIL import Image

from ml.common.case_bundle import BundleError, read, usable_for_training, write


def img(fmt="JPEG", exif=False):
    b = io.BytesIO(); im = Image.new("RGB", (32, 32), (150, 110, 90)); e = Image.Exif()
    if exif: e[0x010F] = "Phone of someone"
    im.save(b, fmt, **({"exif": e} if exif else {})); return b.getvalue()


C = {"schema_version": "1.0", "case_code": "PHC1-0042", "created_utc": "2026-11-30T08:00:00Z", "consent": {"share_for_care": True, "share_for_improvement": False, "recorded_utc": "2026-11-30T08:00:00Z", "method": "screen"},
     "answers": {"itch": 2}, "rules": [], "tier": "LOW", "results": [{"label": "tinea", "p": 0.4}], "models": {"image": "x"}, "photos": [{"file": "photos/a.jpg", "kind": "close_up"}]}


def mk(tmp, ch=None, photos=None):
    c = copy.deepcopy(C); (ch or (lambda c: None))(c); write(tmp / "b.zip", c, photos or {"photos/a.jpg": img()}); return tmp / "b.zip"


def test_round_trip(tmp_path):
    c, p = read(mk(tmp_path)); assert c["case_code"] == "PHC1-0042" and list(p) == ["photos/a.jpg"]


@pytest.mark.parametrize("ch", [lambda c: c["consent"].update(share_for_care=False), lambda c: c["consent"].pop("share_for_improvement"), lambda c: c["answers"].update(name="x"), lambda c: c["answers"].update(a=[{"phone": "1"}]),
                                lambda c: c.update(case_code="Ramesh Kumar"), lambda c: c.update(tier="FINE"), lambda c: c.update(results=[]), lambda c: c["results"][0].update(p=1.2), lambda c: c["photos"][0].update(kind="context"),
                                lambda c: c.update(surprise=1), lambda c: c.update(schema_version="2.0"), lambda c: c["results"][0].update(p=float("nan"))])
def test_refused(tmp_path, ch):
    with pytest.raises(BundleError): mk(tmp_path, ch)


def test_abstained_case_is_allowed(tmp_path): read(mk(tmp_path, lambda c: c.update(results=[], abstained=True)))


@pytest.mark.parametrize("fmt", ["JPEG", "PNG"])
def test_photo_metadata_is_refused(tmp_path, fmt):
    with pytest.raises(BundleError): mk(tmp_path, photos={"photos/a.jpg": img(fmt, exif=True)})


def rewrite(p, fn):
    with zipfile.ZipFile(p) as z: d = {n: z.read(n) for n in z.namelist()}
    fn(d)
    with zipfile.ZipFile(p, "w") as z:
        for n, b in d.items(): z.writestr(n, b)
    return p


@pytest.mark.parametrize("fn", [lambda d: d.update({"photos/a.jpg": img("PNG")}), lambda d: d.update({"../evil.jpg": b"x"}), lambda d: d.update({"photos/b.jpg": img()}), lambda d: d.update({"case.json": b"[]"}), lambda d: d.update({"case.json": b"\xff"}),
                                lambda d: d.pop("case.json"), lambda d: d.update({"photos/a.jpg": b"0" * 13_000_000})])
def test_tampered_or_hostile_bundle_is_refused(tmp_path, fn):
    with pytest.raises(BundleError): read(rewrite(mk(tmp_path), fn))


def test_training_needs_its_own_consent_and_a_doctor():
    c = copy.deepcopy(C); assert not usable_for_training(c); c["doctor_reply"] = {"role": "dermatologist", "diagnosis": "tinea"}; assert not usable_for_training(c)
    c["consent"]["share_for_improvement"] = True; assert usable_for_training(c); c["doctor_reply"]["role"] = "health_worker"; assert not usable_for_training(c)
