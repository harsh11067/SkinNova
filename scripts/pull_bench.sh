#!/usr/bin/env bash
# Pull on-device bench outputs (L7, C5, TL3) into reports/device/.
set -euo pipefail; cd "$(dirname "$0")/.."; . scripts/_adb.sh
D=${1:-reports/device}; mkdir -p "$D"   # optional destination (device_tests.sh: reports/device/qa, reports/device/x86_64)
"$ADB" pull "/sdcard/Android/data/$PKG/files/bench/" "$(wslpath -w "$D")" || echo "no bench outputs yet"
ls -la "$D"/
