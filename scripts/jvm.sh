#!/usr/bin/env bash
# JVM tests + offline APK; old results are removed first so a failed build can never show an earlier run's numbers.
cd "$(dirname "$0")/../android" || exit 1; rm -rf app/build/test-results app/build/qr app/build/bundle
echo 1000 > /proc/self/oom_score_adj      # if memory runs short, Gradle dies first, never a training run
JAVA_HOME=~/android/jdk ANDROID_HOME=~/android/sdk ./gradlew -q --no-daemon --offline -Dorg.gradle.jvmargs="-Xmx${JVM_HEAP:-2048m} -Dfile.encoding=UTF-8" :app:testOfflineDebugUnitTest --rerun "$@" > ../logs/jvm.log 2>&1; rc=$?
echo "GRADLE_EXIT $rc"; [ $rc = 0 ] || grep -vE '^$|^\s+at ' ../logs/jvm.log | head -14 | cut -c1-260
python3 - <<'P'
import glob,xml.etree.ElementTree as ET
t=f=0
for p in sorted(glob.glob('app/build/test-results/testOfflineDebugUnitTest/*.xml')):
    r=ET.parse(p).getroot(); t+=int(r.get('tests')); f+=int(r.get('failures'))+int(r.get('errors'))
    for c in r.iter('testcase'):
        for x in c.findall('failure'): print(' FAIL', c.get('name'), (x.get('message') or '')[:300])
print('JVM tests', t, 'failed', f)
P
[ "$rc" != 0 ] || [ "$(grep -l "<testcase" app/build/test-results/testOfflineDebugUnitTest/*.xml 2>/dev/null | wc -l)" -gt 0 ] || rc=1; exit $rc
