#!/usr/bin/env bash
# Puts the two DINOv2 files of the V8 pair (assets/cv/pair.json) into the APK's assets, stored uncompressed (androidResources noCompress tflite),
# so "SkinNova Advanced" works without a download. Only when V8-PAIR is adopted (docs/rules.md). The files are not in git (.gitignore *.tflite):
# copied from models/big/ when the hash matches, otherwise downloaded from the release links in pair.json; every file is hash-checked.
# scripts/bundle_pair.sh [--remove]
set -euo pipefail; cd "$(dirname "$0")/.."
D=android/app/src/main/assets/cv; SPEC=$D/pair.json
if [ "${1:-}" = "--remove" ]; then rm -f $D/big_dinov2b_int8.tflite $D/big_dinov2b48_int8.tflite; echo "pair removed from the APK assets"; exit 0; fi
python3 - "$SPEC" "$D" <<'PY'
import hashlib, json, shutil, subprocess, sys
from pathlib import Path
spec, d = json.loads(Path(sys.argv[1]).read_text()), Path(sys.argv[2])
local = {"big_dinov2b_int8.tflite": "models/big/dinov2b_int8.tflite", "big_dinov2b48_int8.tflite": "models/big/dinov2b48_int8.tflite"}
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
for m in spec["models"]:
    out = d / m["file"]
    if out.is_file() and out.stat().st_size == m["bytes"] and sha(out) == m["sha256"]: print("ok   ", out); continue
    src = Path(local.get(m["file"], "-"))
    if src.is_file() and sha(src) == m["sha256"]: shutil.copyfile(src, out)
    else: subprocess.run(["curl", "-fL", "--retry", "3", "-o", str(out), m["url"]], check=True)
    assert out.stat().st_size == m["bytes"] and sha(out) == m["sha256"], f"{out}: wrong file"; print("put  ", out)
PY
