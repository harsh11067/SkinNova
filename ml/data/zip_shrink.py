"""Read images straight from a dataset zip and keep only long-side-512/1024 JPEG copies (no extraction: C: is nearly full).
  python -m ml.data.zip_shrink <zip> <out_dir> <long_side> [only_substring|-] [skip_substring|-]
The folder structure inside the zip is kept; csv files are extracted as they are. Unreadable images are counted, never guessed."""
import io
import sys
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from PIL import Image, ImageOps

EXT = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


def chunk(a):
    zp, names, out, side = a
    ok = bad = 0
    with zipfile.ZipFile(zp) as z:
        for n in names:
            parts = [p for p in Path(n).parts if p not in ("..", "/")]
            dst = (Path(out) / Path(*parts)).with_suffix(".jpg")
            if dst.exists():
                ok += 1; continue
            try:
                im = ImageOps.exif_transpose(Image.open(io.BytesIO(z.read(n)))).convert("RGB")
                im.thumbnail((side, side), Image.LANCZOS)
                dst.parent.mkdir(parents=True, exist_ok=True); im.save(dst, "JPEG", quality=93); ok += 1
            except Exception:
                bad += 1
    return ok, bad


def main():
    zp, out, side = sys.argv[1], Path(sys.argv[2]), int(sys.argv[3])
    only, skip = ([*sys.argv[4:], "-", "-"])[:2]
    out.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zp) as z:
        names = [i.filename for i in z.infolist() if not i.is_dir()]
        for n in names:
            if n.lower().endswith(".csv"):
                (out / Path(n).name).write_bytes(z.read(n))
    names = [n for n in names if n.lower().endswith(EXT) and (only == "-" or only.lower() in n.lower()) and (skip == "-" or skip.lower() not in n.lower())]
    jobs = [(zp, names[i:i + 100], str(out), side) for i in range(0, len(names), 100)]
    with ProcessPoolExecutor(8) as ex:
        r = list(ex.map(chunk, jobs))
    print(Path(zp).name, "images", len(names), "ok", sum(a for a, _ in r), "unreadable", sum(b for _, b in r))
    assert sum(a for a, _ in r) > 0


if __name__ == "__main__":
    main()
