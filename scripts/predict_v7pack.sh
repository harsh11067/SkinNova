#!/usr/bin/env bash
# V7-FINAL: phone-file predictions for the new pack members on the validation sets (CPU, restart-safe: each set resumes from its last save).
cd /home/hash/mini/SkinNova/skinnova
for m in "$@"; do
  case $m in dinov2b48) F=models/big/dinov2b48_int8.tflite; S=india_val,val,fitz_val,isic_val;; medsiglip) F=$HOME/skinnova-data/kaggle_out/v7_medx/big_medsiglip48_int8.tflite; S=${MED_SETS:-fitz_val};; esac
  until .venv-export/bin/python -u -m ml.eval.big_judge predict --model $m --file $F --sets $S --threads ${THREADS:-8}; do [ $? = 75 ] || { echo "PREDICT_FAILED $m"; exit 1; }; sleep 600; done
done; echo PREDICT_END
