#!/usr/bin/env bash
# V7-FINAL final exam (docs/rules.md: files fixed 2026-12-07 16:55). india_test is read once: v4b0 (4 views) and the pack (int8 files, temperatures from judge-pack on val).
cd /home/hash/mini/SkinNova/skinnova; export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES-0}
[ -f reports/v7/final_exam.json ] && { echo "final exam already run"; echo EXAM_END; exit 0; }
C=data/processed/v5/preds/v4b0/india_test.csv
[ -f $C ] || { .venv/bin/python -u -m ml.cv.dump_preds --tag _v4b0 --split v4_run1 --test --confirm-once || { echo "DUMP_FAILED"; exit 1; }; }
until [ -f reports/v7/v7pack_ladder.json ] && grep -q CHAIN_END logs/chain_v7pack.log; do
  ps -eo args | grep -q "[c]hain_v7pack.sh" || [ -f reports/v7/v7pack_ladder.json ] || { echo "chain_v7pack stopped without a ladder: run scripts/resume_v7.sh"; exit 1; }
  sleep 600
done
.venv-export/bin/python -u -m ml.eval.final_exam --ladder reports/v7/v7pack_ladder.json --file dinov2b=models/big/dinov2b_int8.tflite \
  --file dinov2b48=models/big/dinov2b48_int8.tflite --file medsiglip=models/big/medsiglip48_int8.tflite --confirm-once; echo "EXAM_EXIT $?"
echo EXAM_END
