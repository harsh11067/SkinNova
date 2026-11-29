"""The Kotlin QR encoder is read back by ZXing (the engine behind most phone scanners) from symbols the JVM test writes to android/app/build/qr.
2026-11-30: all 42 symbols were also bit-identical to python-qrcode; OpenCV's reader missed 9 of them and is not used."""
import numpy as np
import pytest

from ml.common.paths import REPO

zx = pytest.importorskip("zxingcpp")
D = REPO / "android/app/build/qr"
FILES = sorted(D.glob("*.qr")) if D.exists() else []


@pytest.mark.skipif(not FILES, reason="run the JVM tests first")
@pytest.mark.parametrize("f", FILES, ids=lambda f: f.stem)
def test_decodes_to_the_exact_text(f):
    m = np.array([[c == "1" for c in l] for l in f.read_text().split("\n")]); assert m.shape[0] == m.shape[1] and (m.shape[0] - 17) % 4 == 0
    r = zx.read_barcodes(np.pad(np.where(m, 0, 255).astype(np.uint8), 4, constant_values=255).repeat(6, 0).repeat(6, 1)); assert len(r) == 1 and r[0].text == f.with_suffix(".txt").read_text()
