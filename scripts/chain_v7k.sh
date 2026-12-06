#!/usr/bin/env bash
# After the Kaggle V7 kernel: download, then judge V7-L (ladder + PASSION val) and V7-MED-FT (pinned judge). Restart-safe: finished steps are skipped.
cd /home/hash/mini/SkinNova/skinnova; O=~/skinnova-data/kaggle_out/v7; f() { find $O -name "$1" 2>/dev/null | head -1; }
[ -n "$(f best_v7s35l.pt)$(f teacher_logits_t7_med_judge.npz)" ] || bash scripts/fetch_v7k.sh
S=$(f best_v7s35l.pt)
if [ -n "$S" ]; then
  ln -sf "$S" models/cv/ckpt/best_v7s35l.pt; cp "$(f train_v7s35l.json)" reports/v4/
  [ -f reports/v5/ladder_v7s35l.json ] || .venv/bin/python -u -m ml.cv.ladder_v5 --tag _v7s35l; echo "LADDER_EXIT $?"
  [ -f reports/v7/passion_v7s35l_passion_val.json ] || .venv/bin/python -u -m ml.eval.passion_eval --tag _v7s35l; echo "PASSION_L_EXIT $?"
else echo NO_STUDENT; fi
J=$(f teacher_logits_t7_med_judge.npz)
if [ -n "$J" ]; then .venv/bin/python -u -m ml.eval.med_ft_judge --npz "$J"; echo "MED_JUDGE_EXIT $?"; else echo NO_MED_JUDGE; fi
M=$(f best_t7_med.pt)
if [ -n "$M" ]; then ln -sf "$M" models/cv/ckpt/best_t7_med.pt; [ -f reports/v7/passion_t7_med_passion_val.json ] || .venv/bin/python -u -m ml.eval.passion_eval --tag _t7_med; echo "PASSION_MED_EXIT $?"; fi
echo CHAIN_END
