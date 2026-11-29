"""ISIC Archive, clinical photos only (close-up + overview; no dermoscopy): public API, licence and attribution kept per image. ≤ 1024 px. PAD-UFES-20 is skipped (already have it). Restart-safe.
  .venv/bin/python scripts/fetch_isic_clinical.py → data/raw/isic_clinical/{img/*.jpg, meta.jsonl}"""
import io, json, shutil, time, urllib.parse, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from PIL import Image
R = Path(__file__).resolve().parents[1] / "data/raw/isic_clinical"; (R / "img").mkdir(parents=True, exist_ok=True); API = "https://api.isic-archive.com/api/v2/images/search/?"
def get(u, n=5):
    for k in range(n):
        try: return urllib.request.urlopen(urllib.request.Request(u, headers={"User-Agent": "Mozilla/5.0"}), timeout=60).read()
        except Exception as e: err = e; time.sleep(2 * (k + 1))
    raise err
meta = R / "meta.jsonl"
if not (R / "meta.done").exists():
    pad = set(); rows = []
    u = API.replace("search/?", "search/?") + urllib.parse.urlencode({"collections": "406", "limit": 100})
    while u: d = json.loads(get(u)); pad |= {x["isic_id"] for x in d["results"]}; u = d["next"]
    for t in ('image_type:"clinical: close-up"', 'image_type:"clinical: overview"'):
        u = API + urllib.parse.urlencode({"query": t, "limit": 100})
        while u: d = json.loads(get(u)); rows += [x for x in d["results"] if x["isic_id"] not in pad]; u = d["next"]
    meta.write_text("\n".join(json.dumps(x) for x in rows)); (R / "meta.done").touch(); print("meta", len(rows), "PAD skipped", len(pad), flush=True)
rows = [json.loads(l) for l in meta.read_text().splitlines()]; todo = [x for x in rows if not (R / "img" / f"{x['isic_id']}.jpg").exists()]; print("todo", len(todo), flush=True)
def one(x):
    if shutil.disk_usage("/mnt/c").free < 4e9: return "disk"
    try:
        im = Image.open(io.BytesIO(get(x["files"]["full"]["url"]))).convert("RGB"); im.thumbnail((1024, 1024), Image.LANCZOS); f = R / "img" / f"{x['isic_id']}.jpg"; t = f.with_suffix(".tmp"); im.save(t, "JPEG", quality=93); t.rename(f); return "ok"
    except Exception as e: return "err " + type(e).__name__
from collections import Counter
c = Counter()
with ThreadPoolExecutor(24) as ex:
    for i, r in enumerate(ex.map(one, todo)):
        c[r] += 1
        if i % 1000 == 0: print(i, dict(c), flush=True)
n = len(list((R / "img").glob("*.jpg"))); print("ISIC_DONE", dict(c), n, "of", len(rows), flush=True)
if n == len(rows): (R / ".done").touch()
