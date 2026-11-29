"""SkinNova case bundle v1 (plan_v5 §4.4): zip = case.json + photos. Open format, readable without SkinNova. Pure stdlib.
A bundle is refused unless consent for sharing is recorded, every photo matches its hash, and no identifying field or photo metadata is present."""
from __future__ import annotations

import hashlib
import json
import re
import zipfile
from pathlib import PurePosixPath

VERSION = "1.0"
REQUIRED = {"schema_version": str, "case_code": str, "created_utc": str, "consent": dict, "answers": dict, "rules": list, "tier": str, "results": list, "models": dict, "photos": list}
OPTIONAL = {"concepts": list, "timeline": dict, "doctor_reply": dict, "abstained": bool}
CONSENT = {"share_for_care": bool, "share_for_improvement": bool, "recorded_utc": str, "method": str}
TIERS = ("LOW", "MODERATE", "HIGH", "URGENT"); KINDS = ("close_up", "context", "second_site"); MAX_PHOTO, MAX_TOTAL = 12_000_000, 40_000_000
BANNED = re.compile(r"^(name|full_?name|patient_?name|phone|mobile|email|address|aadhaar|abha|dob|date_of_birth|gps|latitude|longitude|device_id|imei)$", re.I)
CODE = re.compile(r"^[A-Z0-9-]{3,24}$"); UTC = re.compile(r"^\d{4}-\d\d-\d\dT\d\d:\d\d(:\d\d)?Z$")


class BundleError(ValueError):
    pass


def _banned(o, path=""):
    if isinstance(o, dict):
        for k, v in o.items():
            if BANNED.match(str(k)):
                raise BundleError(f"identifying field not allowed: {path}{k}")
            _banned(v, f"{path}{k}.")
    elif isinstance(o, list):
        for v in o:
            _banned(v, path)


def has_exif(b: bytes) -> bool:
    """JPEG APP1 / COM or PNG eXIf / text chunks: location, owner and device names live there."""
    if b[:2] == b"\xff\xd8":
        i = 2
        while i + 4 <= len(b) and b[i] == 0xFF:
            m = b[i + 1]
            if m == 0xDA:
                return False
            if m in (0xE1, 0xFE, 0xED):
                return True
            i += 2 + int.from_bytes(b[i + 2:i + 4], "big")
        return False
    if b[:8] == b"\x89PNG\r\n\x1a\n":
        i = 8
        while i + 8 <= len(b):
            n, t = int.from_bytes(b[i:i + 4], "big"), b[i + 4:i + 8]
            if t in (b"eXIf", b"tEXt", b"iTXt", b"zTXt"):
                return True
            i += 12 + n
        return False
    raise BundleError("photo is not JPEG or PNG")


def validate_case(c: dict) -> dict:
    for k, t in REQUIRED.items():
        if not isinstance(c.get(k), t):
            raise BundleError(f"{k}: missing or wrong type")
    extra = set(c) - set(REQUIRED) - set(OPTIONAL)
    if extra:
        raise BundleError(f"unknown fields: {sorted(extra)}")
    for k, t in OPTIONAL.items():
        if k in c and not isinstance(c[k], t):
            raise BundleError(f"{k}: wrong type")
    if c["schema_version"].split(".")[0] != VERSION.split(".")[0]:
        raise BundleError("unsupported schema version")
    _banned(c)
    if not CODE.match(c["case_code"]):
        raise BundleError("case_code must be a code (A-Z, 0-9, -), not a name")
    if not UTC.match(c["created_utc"]) or c["tier"] not in TIERS:
        raise BundleError("created_utc or tier invalid")
    for k, t in CONSENT.items():
        if not isinstance(c["consent"].get(k), t):
            raise BundleError(f"consent.{k}: missing or wrong type")
    if not c["consent"]["share_for_care"]:
        raise BundleError("no consent to share this case")
    if not c["results"] and not c.get("abstained"):
        raise BundleError("no results: a case without an answer must say abstained")
    for r in c["results"]:
        if not isinstance(r, dict) or not isinstance(r.get("label"), str) or not isinstance(r.get("p"), (int, float)) or isinstance(r["p"], bool) or not 0 <= r["p"] <= 1:
            raise BundleError("results need label and p in [0, 1]")
    if not 1 <= len(c["photos"]) <= 3 or [p.get("kind") for p in c["photos"]].count("close_up") < 1:
        raise BundleError("1–3 photos, at least one close_up")
    names = [p.get("file", "") for p in c["photos"]]
    for p in c["photos"]:
        if p.get("kind") not in KINDS or not re.fullmatch(r"photos/[a-z0-9_]{1,32}\.(jpg|png)", p.get("file", "")) or not re.fullmatch(r"[0-9a-f]{64}", p.get("sha256", "")):
            raise BundleError("photo entry invalid")
    if len(set(names)) != len(names):
        raise BundleError("photo listed twice")
    return c


def write(path, case: dict, photos: dict[str, bytes]):
    case = {**case, "photos": [{**p, "sha256": hashlib.sha256(photos[p["file"]]).hexdigest()} for p in case["photos"]]}; validate_case(case)
    if set(photos) != {p["file"] for p in case["photos"]}:
        raise BundleError("photo files and list differ")
    if any(has_exif(b) for b in photos.values()):
        raise BundleError("photo metadata must be removed before sharing")
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("case.json", json.dumps(case, ensure_ascii=False, indent=1))
        for n, b in photos.items():
            z.writestr(n, b)


def read(path) -> tuple[dict, dict[str, bytes]]:
    """A bundle arrives from someone else's device: nothing is extracted to disk, sizes are bounded before reading."""
    with zipfile.ZipFile(path) as z:
        inf = z.infolist(); names = [i.filename for i in inf]
        if len(set(names)) != len(names) or any(PurePosixPath(n).is_absolute() or ".." in PurePosixPath(n).parts or "\\" in n for n in names):
            raise BundleError("unsafe or duplicate file names")
        if len(inf) > 4 or any(i.file_size > MAX_PHOTO for i in inf) or sum(i.file_size for i in inf) > MAX_TOTAL or "case.json" not in names:
            raise BundleError("too many, too large or missing files")
        try:
            c = json.loads(z.read("case.json").decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as e:
            raise BundleError("case.json is not valid JSON") from e
        if not isinstance(c, dict):
            raise BundleError("case.json must be an object")
        validate_case(c); want = {p["file"]: p["sha256"] for p in c["photos"]}
        if set(names) != set(want) | {"case.json"}:
            raise BundleError("photo files and list differ")
        ph = {n: z.read(n) for n in want}
    for n, b in ph.items():
        if hashlib.sha256(b).hexdigest() != want[n]:
            raise BundleError(f"{n} was changed after it was packed")
        if has_exif(b):
            raise BundleError("photo carries metadata")
    return c, ph


def usable_for_training(c: dict) -> bool:
    """Data engine (§2.2): only with separate improvement consent AND a doctor's reply. Care consent alone is never enough."""
    d = c.get("doctor_reply") or {}
    return c["consent"]["share_for_improvement"] is True and d.get("role") in ("dermatologist", "doctor") and bool(d.get("diagnosis"))
