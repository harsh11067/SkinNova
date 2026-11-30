cd /home/hash/mini/SkinNova/skinnova; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
A="--arch vit_base_patch14_reg4_dinov2.lvd142m --size 448 --bs 8 --lr 2.5e-5 --layer-decay 0.75 --wd 0.05 --drop 0.1 --workers 4 --ckpt-blocks --epochs 7 --mix 0.4 --tag _t5_dinov2b"
n=0; while ! grep -q "TRAIN_DONE _t5_dinov2b" logs/train_t5.log; do
  b=$(grep -c '"epoch"' logs/train_t5.log); .venv/bin/python -u -m ml.cv.train_v4 $A --resume >> logs/train_t5.log 2>&1; rc=$?; [ $rc = 0 ] && break
  a=$(grep -c '"epoch"' logs/train_t5.log); echo "CRASH rc=$rc $(date +%T)"; [ "$a" = "$b" ] && n=$((n+1)) || n=0; [ $n -ge 3 ] && { echo NO_PROGRESS; exit 1; }; sleep 20
done; echo "TRAIN_EXIT 0"
.venv/bin/python -u -m ml.cv.teacher_logits --tag _t5_dinov2b; echo "LOGITS_EXIT $?"; echo CHAIN_END
