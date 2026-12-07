#!/usr/bin/env bash
# V7-FINAL pack (docs/rules.md V7-FINAL + export correction): collect the phone files' predictions, import them, judge the pack. Restart-safe; log logs/chain_v7pack.log.
#   DINOv2-48 (float 48->35 sum, sha 8b066d44): local predictor (scripts/predict_v7pack.sh) or Kaggle skinnova-v7-d48q, whichever has a set complete first;
#     the other is compared with it and kept beside, never mixed in.
#   MedSigLIP: Kaggle export run 4 (float sum) -> models/big/medsiglip48_int8.tflite (run 3's file kept as .v1_int8sum) -> 3 Kaggle parts skinnova-v7-medq-q1..q3 -> merge -> import.
cd /home/hash/mini/SkinNova/skinnova; set -a; . ./.env; set +a
K=~/.local/bin/kaggle; KO=~/skinnova-data/kaggle_out; KK=~/skinnova-data/kaggle_kernels; BIG=~/skinnova-data/data/processed/v6/big; PY=.venv/bin/python; export CUDA_VISIBLE_DEVICES=
status() { timeout 60 $K kernels status harsh11067/$1 2>&1 | grep -o 'KernelWorkerStatus\.[A-Z_]*'; }
wait_dl() {   # <kernel> <out dir> <marker in log>: wait until COMPLETE, download, require the marker
  until [ -f "$2/DONE" ]; do
    st=$(status $1)
    case "$st" in
      *COMPLETE) mkdir -p "$2"; timeout 3600 $K kernels output harsh11067/$1 -p "$2" 2>&1 | grep -v outdated | tail -1
                 if grep -q "$3" "$2"/*.log 2>/dev/null; then touch "$2/DONE"; echo "$(date +%T) $1 downloaded"; else echo "$(date +%T) $1: COMPLETE without $3"; return 1; fi ;;
      *ERROR*|*CANCEL*) echo "$(date +%T) $1: $st"; return 1 ;;
      *) sleep 600 ;;
    esac
  done
}
split_n() { $PY -c "import pandas as pd; print(len(pd.read_csv('data/splits/v4/$1.csv', usecols=['img'])))"; }
rows() { $PY -c "import numpy as np; z = np.load('$1'); print(len(z['img']) if str(z['sha256']) == '$2' else -1)"; }
D48SHA=$($PY -c "import json; print(json.load(open('reports/v7/big_export_dinov2b48.json'))['int8']['sha256'])")

# ---- MedSigLIP: corrected export, then the 3 prediction parts (pushed here, after the export exists)
if [ ! -f $BIG/medsiglip_val.npz ]; then
  if [ ! -f $KO/v7_medx4/DONE ]; then
    wait_dl skinnova-v7-med-export $KO/v7_medx4 EXPORT_DONE || exit 1
    grep -q '"sum_op"' $KO/v7_medx4/big_medsiglip48.json || { echo "export without the float sum op"; exit 1; }
    [ -f models/big/medsiglip48_int8.v1_int8sum.tflite ] || mv models/big/medsiglip48_int8.tflite models/big/medsiglip48_int8.v1_int8sum.tflite
    cp $KO/v7_medx4/big_medsiglip48_int8.tflite models/big/medsiglip48_int8.tflite; cp $KO/v7_medx4/big_medsiglip48.json reports/v7/big_export_medsiglip48.json
    grep -h 'parity40\|s_per_photo\|sum_op' -A1 $KO/v7_medx4/big_medsiglip48.json | tr -d '\n '; echo
  fi
  for q in q1 q2 q3; do
    st=$(status skinnova-v7-medq-$q)
    if [ -z "$st" ]; then until timeout 300 $K kernels push -p $KK/v7_medq_$q 2>&1 | grep -v outdated | grep -q "successfully pushed"; do echo "$(date +%T) push $q waits for a CPU session"; sleep 900; done; echo "$(date +%T) pushed $q"; sleep 60; fi
  done
  for q in q1 q2 q3; do wait_dl skinnova-v7-medq-$q $KO/v7_medq/$q PREDICT_DONE || exit 1; done
  MS=$($PY -c "import json; print(json.load(open('$KO/v7_medx4/big_medsiglip48.json'))['int8_sha256'])")
  $PY -m ml.eval.kaggle_parts merge --out $KO/v7_medq/med_all.npz --sha $MS $KO/v7_medq/q1/medq_q1.npz $KO/v7_medq/q2/medq_q2.npz $KO/v7_medq/q3/medq_q3.npz || exit 1
  $PY -m ml.eval.big_judge import-kaggle --model medsiglip --npz $KO/v7_medq/med_all.npz --file models/big/medsiglip48_int8.tflite --report $KO/v7_medx4/big_medsiglip48.json || exit 1
  grep -h kaggle_cpu_s_per_photo $KO/v7_medq/q*/medq_q*.json
fi

# ---- DINOv2-48 (corrected file): sets the local predictor finished are kept; the rest come from Kaggle
need=""; for s in india_val val isic_val fitz_val; do [ "$(rows $BIG/dinov2b48_$s.npz $D48SHA 2>/dev/null)" = "$(split_n $s)" ] || need="$need,$s"; done
if [ -n "$need" ]; then
  wait_dl skinnova-v7-d48q $KO/v7_d48q PREDICT_DONE || exit 1
  for p in $(ps -eo pid,args | awk '/[p]redict_v7pack.sh dinov2b48/{print $1}') $(ps -eo pid,args | awk '/[b]ig_judge predict --model dinov2b48/{print $1}'); do kill $p && echo "stopped local DINOv2-48 predictor $p"; done; sleep 5
  need=""
  for s in india_val val isic_val fitz_val; do
    f=$BIG/dinov2b48_$s.npz
    if [ -f $f ]; then
      $PY -m ml.eval.kaggle_parts compare --kaggle $KO/v7_d48q/d48q.npz --local $f --set $s
      [ "$(rows $f $D48SHA)" = "$(split_n $s)" ] && continue
      mv $f ${f%.npz}.partial_local.npz
    fi
    need="$need,$s"
  done
  [ -z "$need" ] || $PY -m ml.eval.big_judge import-kaggle --model dinov2b48 --npz $KO/v7_d48q/d48q.npz --file models/big/dinov2b48_int8.tflite --report $KO/v7_d48q/d48q.json --sets ${need#,} || exit 1
fi

# ---- the pack's ladder (device item open until the phone run: None never passes)
[ -f reports/v7/v7pack_ladder.json ] || $PY -m ml.eval.big_judge judge-pack --members dinov2b,dinov2b48,medsiglip --name v7pack; echo "JUDGE_EXIT $?"
echo CHAIN_END
