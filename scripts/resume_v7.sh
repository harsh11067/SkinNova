#!/usr/bin/env bash
# After a PC/WSL restart during the V7 round: restarts only what is not finished. Kaggle (skinnova-v7-ssl) runs in the cloud and is not affected.
cd /home/hash/mini/SkinNova/skinnova
if grep -q CHAIN_END logs/chain_v7ssl.log 2>/dev/null; then echo "V7-SSL already judged: reports/v7/ssl_judge.json"; exit 0; fi
if ps -eo args | grep -q "[c]hain_v7ssl.sh"; then echo "chain_v7ssl already running"; exit 0; fi
grep -q CHAIN_END logs/chain_v7med.log 2>/dev/null || { echo "chain_v7med not finished: starting it"; setsid nohup bash scripts/chain_v7med.sh > logs/chain_v7med.log 2>&1 < /dev/null & }
echo "--- restarted $(date '+%F %T')" >> logs/chain_v7ssl.log
setsid nohup bash scripts/chain_v7ssl.sh >> logs/chain_v7ssl.log 2>&1 < /dev/null &
sleep 2; ps -eo pid,args | grep "[c]hain_v7" | cut -c1-80; echo "logs: logs/chain_v7ssl.log, logs/train_t7_ssl.log (the fine-tune resumes from its last saved epoch)"
