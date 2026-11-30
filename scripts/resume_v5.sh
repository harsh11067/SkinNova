#!/usr/bin/env bash
# After a WSL restart: relaunch whatever of the v5 work is unfinished (training resumes from its last epoch). Safe to run twice.
cd "$(dirname "$0")/.."; run() { ps -eo comm,args | awk -v p="$1" '$1=="bash" && index($0,p)' | grep -q .; }
run scripts/disk_guard.sh || { rm -f logs/guard.log; setsid nohup bash scripts/disk_guard.sh > /dev/null 2>&1 < /dev/null & echo "guard started"; }
grep -q "CHAIN_END" logs/train_v5b0.log 2>/dev/null || run logs/chain_v5b0.sh || { setsid nohup bash -c 'echo $$ > logs/guard.pids; exec bash logs/chain_v5b0.sh' >> logs/train_v5b0.log 2>&1 < /dev/null & echo "training resumed"; }
grep -q "ALL_DONE\|V5_ERROR" logs/kaggle_watch5.log 2>/dev/null || run logs/kaggle_watch5.sh || { setsid nohup bash logs/kaggle_watch5.sh >> logs/kaggle_watch5.log 2>&1 < /dev/null & echo "Kaggle watcher started"; }
sleep 1; grep '"epoch"' logs/train_v5b0.log | tail -1 | cut -c1-120; tail -1 logs/kaggle_watch5.log
