#!/usr/bin/env bash
# Safety net after chain_v7k: (1) redo any judging that failed (e.g. GPU memory taken by another job); (2) if the Kaggle session was cut before it copied
# MedSigLIP's final model and judge outputs, rebuild them from last_t7_med.pt, but only if all 3 epochs finished (V7-MED-FT recipe), and judge locally.
cd /home/hash/mini/SkinNova/skinnova; O=~/skinnova-data/kaggle_out/v7; f() { find $O -name "$1" 2>/dev/null | head -1; }
gpu_free() { until [ "$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)" -ge "$1" ]; do sleep 300; done; }
until grep -q CHAIN_END logs/chain_v7k.log 2>/dev/null; do sleep 300; done
if [ -n "$(f best_v7s35l.pt)" ] && { [ ! -f reports/v5/ladder_v7s35l.json ] || [ ! -f reports/v7/passion_v7s35l_passion_val.json ]; }; then gpu_free 2500; bash scripts/chain_v7k.sh; fi
if [ ! -f reports/v7/med_ft_judge.json ]; then
  J=$(f teacher_logits_t7_med_judge.npz)
  if [ -z "$J" ]; then
    LP=$(f last_t7_med.pt); [ -n "$LP" ] || { echo "NO_MEDSIGLIP_OUTPUT"; exit 1; }
    .venv/bin/python - "$LP" "$O/best_t7_med.pt" <<'PY' || exit 1
import json, sys, torch
k = torch.load(sys.argv[1], map_location="cpu", weights_only=False); print("last_t7_med epochs done:", k["ep"], "history:", [round(h.get("india_val", {}).get("top3", 0), 4) for h in k["h"]], flush=True)
if k["ep"] < 3: print("MEDSIGLIP_INCOMPLETE: the recipe is 3 epochs; no verdict from a partial run"); sys.exit(3)
cl = json.load(open("data/splits/v4/classes.json"))["classes"]; sd = {a.removeprefix("module."): (b.half() if b.is_floating_point() else b) for a, b in k["e"].items()}
torch.save({"arch": "medsiglip", "size": 448, "mean": (0.5,) * 3, "std": (0.5,) * 3, "classes": cl, "state_dict": sd, "args": {"rebuilt_from": "last_t7_med.pt (EMA, epoch 3)"}}, sys.argv[2]); print("rebuilt", sys.argv[2])
PY
    ln -sf "$O/best_t7_med.pt" models/cv/ckpt/best_t7_med.pt; gpu_free 4500
    .venv/bin/python -u -m ml.cv.teacher_logits --tag _t7_med --sets india_val,val,isic_val --out teacher_logits_t7_med_judge.npz || exit 1; J=models/cv/teacher_logits_t7_med_judge.npz
  fi
  .venv/bin/python -u -m ml.eval.med_ft_judge --npz "$J"; echo "MED_JUDGE_EXIT $?"
fi
M=$(f best_t7_med.pt); if [ -n "$M" ] && [ ! -f reports/v7/passion_t7_med_passion_val.json ]; then ln -sf "$M" models/cv/ckpt/best_t7_med.pt; gpu_free 4500; .venv/bin/python -u -m ml.eval.passion_eval --tag _t7_med; echo "PASSION_MED_EXIT $?"; fi
echo CHAIN_END
