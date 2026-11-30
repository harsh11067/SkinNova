#!/usr/bin/env bash
# CPU work that waits for the local teacher (logs/train_t5.log: CHAIN_END or NO_PROGRESS) AND for every other training: one step at a time, lowest priority. Safe to run again: a finished step is
# skipped, predictions continue where they stopped. The predictor leaves with 75 when a training starts or memory is low, and the step is tried again later. No GPU, Kaggle, phone, push or test set.
# setsid nohup bash scripts/queue_v6.sh >> <main checkout>/logs/queue_v6.log 2>&1 < /dev/null &
cd "$(dirname "$0")/.." || exit 1; M=$HOME/mini/SkinNova/skinnova; D=$HOME/skinnova-data; B=$D/kaggle_out/v6_big; Q=$D/data/processed/v6; export CUDA_VISIBLE_DEVICES=
[ -f reports/v6/big_ladder.json ] && { echo "already judged: reports/v6/big_ladder.json is the reported result and is not rewritten"; exit 0; }
exec 9> "$Q/queue.lock"; flock -n 9 || { echo "already queued"; exit 0; }
room() { [ "$(df -BM --output=avail /mnt/c | tail -1 | tr -dc 0-9)" -ge 4000 ] && [ "$(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo)" -ge 2500 ] && ! pgrep -f 'python.* -m ml\.cv\.' > /dev/null && ! pgrep -f 'bash logs/chain_' > /dev/null; }
wait_room() { room && return; echo "$(date +%T) waiting: training, memory or C:"; until room; do sleep 60 9>&-; done; }
step() { local n=$1 rc; shift; while :; do wait_room; nice -n 19 "$@"; rc=$?; [ $rc = 75 ] || break; done; echo "$(date +%T) ${n}_EXIT $rc"; return $rc; }
echo "$(date +%T) QUEUED"; until grep -qE 'CHAIN_END|NO_PROGRESS' "$M/logs/train_t5.log"; do sleep 60 9>&-; done
[ -f "$Q/med_india_val.npz" ] || step MED "$M/.venv/bin/python" -u -m ml.cv.med_head --dir "$D/kaggle_out/v6_med" --save "$Q/med_india_val.npz" --report "$Q/med_head_rerun.json"
grep -q medsiglip reports/v6/selective_big.json 2>/dev/null || step SELECTIVE "$M/.venv/bin/python" -u -m ml.eval.selective_big --med "$Q/med_india_val.npz"
step MONET "$M/.venv-export/bin/python" -u -m ml.eval.big_judge predict --model monet --file "$B/big_monet_int8.tflite" --sets fitz_val || { echo QUEUE_FAILED; exit 1; }
step DINO "$M/.venv-export/bin/python" -u -m ml.eval.big_judge predict --model dinov2b --file "$D/models/big/dinov2b_int8.tflite" --sets india_val,isic_val,fitz_val,val || { echo QUEUE_FAILED; exit 1; }
step JUDGE "$M/.venv/bin/python" -u -m ml.eval.big_judge judge; echo "$(date +%T) QUEUE_END"
