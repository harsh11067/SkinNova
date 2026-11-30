"""Phone tests may never erase a user's data: whatever deleteEverything erases, requireNoPersonalData must look for, and every erasing test must ask it first."""
import re

import pytest

from ml.common.paths import REPO

A = REPO / "android/app/src"
LIB = (A / "main/java/com/skinnova/app/ui/screens/Library.kt").read_text()
GUARD = re.search(r"suspend fun requireNoPersonalData.*?\n}\n", (A / "androidTest/java/com/skinnova/app/NavFlowTests.kt").read_text(), re.S).group(0)
# what deleteEverything erases -> what the guard must check
COVER = {"clearMetrics": "captureRefs", "clearCaptures": "captureRefs", "clearSpots": "allSpots", "clearAnalyses": "analysisCount", "images.deleteAll": "images.count", "profiles.delete": "profile.enc", "FieldStore": "field_register.enc", "setMedTimes": "settings.medTimes", "setVillage": "settings.village"}
KNOWN_NOT_PERSONAL = {"cacheDir", "cancelAllWorkByTag", "deleteModels", "clearSession"}


def body(): return re.search(r"suspend fun deleteEverything.*?\n}\n", LIB, re.S).group(0)


def erases(b): return set(re.findall(r"\bd\.(clear\w+)\(", b)) | {m for m in re.findall(r"\bc\.(\w+\.delete\w*)\(", b)} | set(re.findall(r"features\.(\w+Store)\(", b)) | set(re.findall(r"settings\.(set\w+)\(", b))


def test_every_erased_thing_is_known_and_checked():
    e = {x for x in erases(body()) if x.split(".")[-1] not in KNOWN_NOT_PERSONAL}
    assert e == set(COVER), "deleteEverything changed: extend the guard and COVER"
    for x in e: assert COVER[x] in GUARD, x
    assert "lock.enabled" in GUARD and "assumeTrue(" in GUARD and "!personal" in GUARD


@pytest.mark.parametrize("x", sorted(set(COVER.values())))
def test_the_check_would_notice_a_hole(x):
    assert any(COVER[k] not in GUARD.replace(x, "") for k in COVER)


@pytest.mark.parametrize("f", sorted((A / "androidTest/java/com/skinnova/app").glob("*.kt")), ids=lambda f: f.stem)
def test_erasing_tests_ask_the_guard_first(f):
    t = f.read_text(); calls = [m.start() for m in re.finditer(r"(?<!fun )deleteEverything\(vm", t)]
    if calls: assert 0 <= t.find("        requireNoPersonalData()") < calls[0]


def test_class_wide_cleanup_does_nothing_when_the_guard_refused():
    t = (A / "androidTest/java/com/skinnova/app/NavFlowTests.kt").read_text(); td = t[t.index("@After fun tearDown"):]
    assert td.index("isInitialized) return@runBlocking") < td.index("deleteEverything(vm") and t.index("requireNoPersonalData()\n        realLlm") < t.index("vm = SessionViewModel(app)")
