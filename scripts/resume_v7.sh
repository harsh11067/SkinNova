#!/usr/bin/env bash
# After a PC/WSL restart during the V7 round: restarts only what is not finished. Kaggle runs in the cloud and is not affected.
#   (chain_v7ssl.sh stopped 2026-12-07: V7-SSL not run, rules.md)
#   chain_v7exam.sh  v4b0 india_test predictions -> waits for the ladder -> final exam ONCE (reports/v7/final_exam.json)
#   chain_v7pack.sh  phone-file predictions (Kaggle + local) -> import -> judge-pack (reports/v7/v7pack_ladder.json)
#   predict_v7pack.sh dinov2b48   local DINOv2-48 predictions (pause while a training runs)
cd /home/hash/mini/SkinNova/skinnova
start() {   # <process name> <log> <command...>: not if its log says it finished, not twice
  local name=$1 log=$2; shift 2
  if grep -q "CHAIN_END\|PREDICT_END" "$log" 2>/dev/null; then echo "$name: finished"; return; fi
  if ps -eo args | grep -q "[${name:0:1}]${name:1}"; then echo "$name: already running"; return; fi
  echo "--- restarted $(date '+%F %T')" >> "$log"; setsid nohup "$@" >> "$log" 2>&1 < /dev/null & echo "started: $*"
}
grep -q CHAIN_END logs/chain_v7med.log 2>/dev/null || { echo "chain_v7med not finished: starting it"; setsid nohup bash scripts/chain_v7med.sh > logs/chain_v7med.log 2>&1 < /dev/null & }
start chain_v7pack.sh logs/chain_v7pack.log bash scripts/chain_v7pack.sh
grep -q EXAM_END logs/chain_v7exam.log 2>/dev/null || start chain_v7exam.sh logs/chain_v7exam.log bash scripts/chain_v7exam.sh
start "predict_v7pack.sh dinov2b48" logs/predict_dinov2b48_v2.log bash scripts/predict_v7pack.sh dinov2b48
sleep 2; ps -eo pid,args | grep "[c]hain_v7\|[p]redict_v7pack" | cut -c1-80
echo "logs: logs/chain_v7exam.log, logs/chain_v7pack.log, logs/predict_dinov2b48_v2.log"
