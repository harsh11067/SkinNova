#!/usr/bin/env bash
# V7-SSL after Kaggle (2026-12-07: first run stopped at epoch 22 by the 12 h limit; default now the resume kernel skinnova-v7-ssl-resume -> kaggle_out/v7_ssl_resume): download the pre-trained backbone, fine-tune with the exact _t5_dinov2b recipe on the same (pre-PASSION) training set, judge. Restart-safe.
cd /home/hash/mini/SkinNova/skinnova; set -a; . ./.env; set +a; K=~/.local/bin/kaggle; KN=${SSL_KERNEL:-skinnova-v7-ssl-resume}; O=~/skinnova-data/kaggle_out/${SSL_OUT:-v7_ssl_resume}; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
if ! ls $O/**/ssl_backbone_e*.pt $O/ssl_backbone_e*.pt >/dev/null 2>&1; then
  while timeout 60 $K kernels status harsh11067/$KN 2>&1 | grep -q "RUNNING\|QUEUED"; do sleep 900; done
  timeout 60 $K kernels status harsh11067/$KN 2>&1 | grep -v outdated; mkdir -p $O; timeout 7200 $K kernels output harsh11067/$KN -p $O 2>&1 | grep -v outdated | tail -2
fi
BB=$(find $O -name "ssl_backbone_e*.pt" | sort -V | tail -1); [ -n "$BB" ] || { echo NO_BACKBONE; exit 1; }
E=$(basename "$BB" .pt | sed 's/.*_e//'); echo "backbone $BB epoch $E"; tail -2 $(find $O -name log.jsonl | head -1) | cut -c1-300
[ "$E" -ge 25 ] || { echo "NEED_RESUME (epoch $E of 25)"; exit 2; }
until grep -q CHAIN_END logs/chain_v7med.log 2>/dev/null; do sleep 300; done        # GPU free of the V7-L / MedSigLIP judging
until [ "$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)" -ge 5000 ]; do sleep 300; done   # the 448-px fine-tune needs the whole 6 GB card
L=logs/train_t7_ssl.log
A="--split v4pre --backbone $BB --arch vit_base_patch14_reg4_dinov2.lvd142m --size 448 --bs 8 --lr 2.5e-5 --layer-decay 0.75 --wd 0.05 --drop 0.1 --workers 4 --ckpt-blocks --epochs 7 --mix 0.4 --tag _t7_ssl"
n=0; while ! grep -q "TRAIN_DONE _t7_ssl" $L 2>/dev/null; do
  b=$(grep -c '"epoch"' $L 2>/dev/null); .venv/bin/python -u -m ml.cv.train_v4 $A --resume >> $L 2>&1; rc=$?; [ $rc = 0 ] && break
  a=$(grep -c '"epoch"' $L); echo "CRASH rc=$rc $(date +%T)"; [ "$a" = "$b" ] && n=$((n+1)) || n=0; [ $n -ge 3 ] && { echo NO_PROGRESS; exit 1; }; sleep 30
done; echo "TRAIN_EXIT 0"
[ -f models/cv/teacher_logits_t7_ssl.npz ] || .venv/bin/python -u -m ml.cv.teacher_logits --tag _t7_ssl --sets val,india_val,isic_val,fitz_val --out teacher_logits_t7_ssl.npz; echo "LOGITS_EXIT $?"
.venv/bin/python -u -m ml.eval.ssl_judge --cand models/cv/teacher_logits_t7_ssl.npz; echo "SSL_JUDGE_EXIT $?"; echo CHAIN_END
