#!/usr/bin/env bash
# Private copy of the user's data inside the app's own storage before a phone test (nothing leaves the phone), and the comparison / removal afterwards.  scripts/phone_safety.sh copy|check|remove . Exits non-zero unless the copy is complete.
cd "$(dirname "$0")/.." || exit 1; . scripts/_adb.sh; R() { timeout 60 "$ADB" shell "run-as $PKG sh" 2>&1 | tr -d '\r'; }; "$ADB" shell am force-stop $PKG < /dev/null
case "$1" in
copy) out=$(R <<'S'
cd /data/data/com.skinnova.app && rm -rf no_backup/pretest && mkdir -p no_backup/pretest/files && cp -a shared_prefs databases no_backup/pretest/ && { [ ! -d files/images ] || cp -a files/images no_backup/pretest/files/; } && for f in files/*.enc; do [ ! -f $f ] || cp -a $f no_backup/pretest/files/; done
n=0; d=0; for f in $(find shared_prefs databases files/images files/*.enc -type f 2>/dev/null); do n=$((n+1)); cmp -s $f no_backup/pretest/$f || d=$((d+1)); done; echo "RESULT files $n different $d photos $(ls files/images 2>/dev/null | wc -l)"
S
); echo "$out" | grep RESULT; echo "$out" | grep -qE "RESULT files [1-9][0-9]* different 0" || { echo "NO SAFETY COPY"; exit 1; } ;;
check) R <<'S'
cd /data/data/com.skinnova.app; [ -d no_backup/pretest ] || { echo "no copy"; exit 1; }; cd no_backup/pretest; n=0; d=0; for f in $(find . -type f); do n=$((n+1)); cmp -s $f ../../$f || { d=$((d+1)); echo "changed $f"; }; done; echo "compared $n changed $d photos now $(ls ../../files/images | wc -l)"
S
;;
remove) R <<'S'
cd /data/data/com.skinnova.app; rm -rf no_backup/pretest; ls no_backup | tr '\n' ' '
S
;;
*) exit 2;; esac
