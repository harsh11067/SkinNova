#!/usr/bin/env bash
# Scan every commit not yet on GitHub, then fast-forward push (Harsh's standing OK, 2026-11-30). Refuses on secrets, private paths, photos, patient ids or large files.
cd "$(dirname "$0")/.." || exit 1; git fetch -q origin || exit 1
[ "$(git rev-list --count HEAD..origin/main)" = 0 ] || { echo "REFUSED: remote is ahead"; exit 1; }
bad=$(git log -p origin/main..HEAD -- . ':!scripts/push_checked.sh' | grep -aE '^\+' | grep -anE 'hf_[A-Za-z0-9]{20,}|ghp_|github_pat|AKIA[0-9A-Z]{16}|sk-[A-Za-z0-9]{20,}|AIza[0-9A-Za-z_-]{30}|BEGIN [A-Z ]*PRIVATE KEY|KGAT_|@gmail|/mnt/c/Users/|SUB[0-9]{5}' | cut -c1-120)
files=$(git rev-list --objects origin/main..HEAD | git cat-file --batch-check='%(objecttype) %(objectsize) %(rest)' | awk '$1=="blob" && ($3 ~ /\.(jpe?g|png|npz|npy|pt|onnx|zip|keystore|jks|pem)$/ || $3 ~ /(^|\/)\.env/ || ($2>2000000 && $3 !~ /assets\/cv\/[a-z_0-9]+\.tflite$/))')
[ -z "$bad$files" ] || { echo "REFUSED"; echo "$bad"; echo "$files"; exit 1; }
git push -q origin HEAD:main && [ "$(git rev-parse HEAD)" = "$(git ls-remote origin refs/heads/main | cut -f1)" ] && echo "PUSHED $(git rev-parse --short HEAD)"
