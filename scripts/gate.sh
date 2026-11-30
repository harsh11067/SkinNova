#!/usr/bin/env bash
# Everything that must pass before a push: JVM tests really executed (no cache replay), pytest with 0 failed and 0 skipped, offline APK without INTERNET; then the push scan.
cd "$(dirname "$0")/.." || exit 1; rm -f android/app/build/outputs/apk/offline/debug/*.apk
scripts/jvm.sh :app:assembleOfflineDebug :app:compileOfflineDebugAndroidTestKotlin || { echo "GATE: JVM failed"; exit 1; }
t=$(.venv/bin/python -m pytest -q ml/tests 2>&1 | tail -1); echo "$t"; echo "$t" | grep -qE '[0-9]+ passed' && ! echo "$t" | grep -qE 'failed|skipped|error' || { echo "GATE: pytest failed or skipped tests"; exit 1; }
A=android/app/build/outputs/apk/offline/debug/app-offline-debug.apk; P=$(ls ~/android/sdk/build-tools/*/aapt2 | tail -1); perms=$("$P" dump permissions "$A") || { echo "GATE: APK unreadable"; exit 1; }
! echo "$perms" | grep -q INTERNET || { echo "GATE: INTERNET permission"; exit 1; }; echo "APK $(stat -c %s $A) bytes, no INTERNET"
scripts/push_checked.sh
