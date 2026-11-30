#!/usr/bin/env bash
# CPU work that waits for the local teacher to end (logs/train_t5.log: CHAIN_END or NO_PROGRESS), then runs one step at a time at the lowest priority. Safe to run again: a finished step is skipped,
# predictions continue where they stopped. No GPU, no Kaggle, no phone, no push, no test set.
# setsid nohup bash scripts/queue_v6.sh >> <main checkout>/logs/queue_v6.log 2>&1 < /dev/null &
cd "$(dirname "$0")/.." || exit 1; M=$HOME/mini/SkinNova/skinnova; D=$HOME/skinnova-data; B=$D/kaggle_out/v6_big; Q=$D/data/processed/v6; export CUDA_VISIBLE_DEVICES=
exec 9> "$Q/queue.lock"; flock -n 9 || { echo "already queued"; exit 0; }
room() { [ "$(df -BM --output=avail /mnt/c | tail -1 | tr -dc 0-9)" -ge 4000 ] || { echo "C: below 4 GB, stopped"; exit 1; }; }
echo "$(date +%T) QUEUED"; until grep -qE 'CHAIN_END|NO_PROGRESS' "$M/logs/train_t5.log"; do sleep 60; done; echo "$(date +%T) teacher ended"; room
[ -f "$Q/med_india_val.npz" ] || nice -n 19 "$M/.venv/bin/python" -u -m ml.cv.med_head --dir "$D/kaggle_out/v6_med" --save "$Q/med_india_val.npz" --report "$Q/med_head_rerun.json"; echo "$(date +%T) MED_EXIT $?"
nice -n 19 "$M/.venv/bin/python" -u -m ml.eval.selective_big --med "$Q/med_india_val.npz"; echo "$(date +%T) SELECTIVE_EXIT $?"; room
nice -n 19 "$M/.venv-export/bin/python" -u -m ml.eval.big_judge predict --model monet --file "$B/big_monet_int8.tflite" --sets fitz_val; echo "$(date +%T) MONET_EXIT $?"; room
nice -n 19 "$M/.venv-export/bin/python" -u -m ml.eval.big_judge predict --model dinov2b --file "$D/models/big/dinov2b_int8.tflite" --sets india_val,isic_val,fitz_val,val; echo "$(date +%T) DINO_EXIT $?"
nice -n 19 "$M/.venv/bin/python" -u -m ml.eval.big_judge judge; echo "$(date +%T) JUDGE_EXIT $? QUEUE_END"
