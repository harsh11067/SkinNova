cd /home/hash/mini/SkinNova/skinnova; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True; L=logs/train_s48.log
# V6-KD (docs/rules.md): B0@384, 48 classes, both CV1-passing 48-class teachers, 20 epochs, no mix, alpha 0.7; then the ladder and the parity report
K=/home/hash/skinnova-data/models/cv/teacher_logits_t5_dinov2b.npz,/home/hash/skinnova-data/kaggle_out/v5_monet/teacher_logits_t5_monet.npz
A="--arch efficientnet_b0.ra_in1k --size 384 --bs 32 --lr 4e-4 --workers 4 --epochs 20 --kd $K --alpha 0.7 --tag _v6s48"
n=0; while ! grep -q "TRAIN_DONE _v6s48" $L; do
  b=$(grep -c '"epoch"' $L); .venv/bin/python -u -m ml.cv.train_v4 $A --resume; rc=$?; [ $rc = 0 ] && break
  a=$(grep -c '"epoch"' $L); echo "CRASH rc=$rc $(date +%T)"; [ "$a" = "$b" ] && n=$((n+1)) || n=0; [ $n -ge 3 ] && { echo NO_PROGRESS; exit 1; }; sleep 20
done; echo "TRAIN_EXIT 0"
.venv/bin/python -m ml.cv.ladder_v5 --tag _v6s48 > /dev/null; echo "LADDER1_EXIT $?"
.venv-export/bin/python -m ml.cv.export_v4 --tag _v6s48 --parity-only > logs/parity_v6s48.log 2>&1; echo "PARITY_EXIT $?"
.venv/bin/python -m ml.cv.ladder_v5 --tag _v6s48 > logs/ladder_v6s48.log 2>&1; echo "LADDER2_EXIT $?"; echo CHAIN_END
