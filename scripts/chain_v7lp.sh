#!/usr/bin/env bash
# V7-LP (docs/rules.md): PASSION student, local RTX 3050 only. Restart-safe: rerun this script; finished steps are skipped.
cd /home/hash/mini/SkinNova/skinnova; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True; L=logs/train_v7s35lp.log
[ -f models/cv/teacher_logits_t_monet_p.npz ] || { .venv/bin/python -u -m ml.data.passion kd35 || { echo "KD35_FAILED"; exit 1; }; }
A="--split v7p35 --arch efficientnet_b0.ra_in1k --size 384 --bs 32 --lr 4e-4 --workers 4 --kd models/cv/teacher_logits_t_dinov2b_p.npz,models/cv/teacher_logits_t_monet_p.npz --alpha 0.7 --sus-weight 2.0 --epochs 20 --tag _v7s35lp"
n=0; while ! grep -q "TRAIN_DONE _v7s35lp" $L 2>/dev/null; do
  b=$(grep -c '"epoch"' $L 2>/dev/null); .venv/bin/python -u -m ml.cv.train_v4 $A --resume >> $L 2>&1; rc=$?; [ $rc = 0 ] && break
  a=$(grep -c '"epoch"' $L); echo "CRASH rc=$rc $(date +%T)"; [ "$a" = "$b" ] && n=$((n+1)) || n=0; [ $n -ge 3 ] && { echo NO_PROGRESS; exit 1; }; sleep 20
done; echo "TRAIN_EXIT 0"
[ -f reports/v5/ladder_v7s35lp.json ] || .venv/bin/python -u -m ml.cv.ladder_v5 --tag _v7s35lp; echo "LADDER_EXIT $?"
[ -f reports/v7/passion_v7s35lp_passion_val.json ] || .venv/bin/python -u -m ml.eval.passion_eval --tag _v7s35lp; echo "PASSION_VAL_EXIT $?"
echo CHAIN_END
