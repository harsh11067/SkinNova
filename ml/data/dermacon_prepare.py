"""Verify the Kaggle mirror of DermaCon-IN against the official Harvard Dataverse zips (name + size + CRC-32 for all 5,450 images),
then keep 1024-px EXIF-free copies (data/raw/dermacon_in/img1024) and delete the bulky originals. Any mismatch → hard fail, nothing deleted."""
import io
import json
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from PIL import Image, ImageOps

from ml.common.paths import RAW, REPORTS, report_meta

D = RAW / "dermacon_in"
Z = RAW / "dermacon_kaggle" / "dermacon-in-dataset.zip"      # read in place, never extracted (C: is nearly full)


def one(a):
    n, crc, size = a
    import zipfile
    with zipfile.ZipFile(Z) as z:
        b = z.read(n)
    if len(b) != size or zlib.crc32(b) != crc:
        return Path(n).name, False
    im = ImageOps.exif_transpose(Image.open(io.BytesIO(b))).convert("RGB")
    im.thumbnail((1024, 1024), Image.LANCZOS)
    im.save(D / "img1024" / Path(n).name, "JPEG", quality=93)
    return Path(n).name, True


def main():
    off = {Path(k).name: v for k, v in json.loads((D / "official_crc.json").read_text()).items()}
    import zipfile
    with zipfile.ZipFile(Z) as z:
        files = {Path(n).name: n for n in z.namelist() if n.lower().endswith((".jpg", ".jpeg", ".png"))}
    miss = sorted(set(off) - set(files))
    (D / "img1024").mkdir(exist_ok=True)
    with ProcessPoolExecutor(10) as ex:
        res = dict(ex.map(one, [(files[n], *off[n]) for n in off if n in files], chunksize=16))
    bad = [n for n, ok in res.items() if not ok]
    rep = {**report_meta(), "official_files": len(off), "mirror_files": len(files), "missing": len(miss), "crc_mismatch": len(bad), "verified": len(res) - len(bad), "examples": (miss + bad)[:10]}
    (REPORTS / "v4").mkdir(exist_ok=True); (REPORTS / "v4" / "dermacon_verify.json").write_text(json.dumps(rep, indent=1))
    print(rep)
    assert not miss and not bad, "mirror does not match the official files"
    Z.unlink()


if __name__ == "__main__":
    main()
