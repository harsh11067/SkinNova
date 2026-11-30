#!/usr/bin/env bash
# After a WSL restart: relaunch whatever of the v5 work is unfinished (training resumes from its last epoch). Safe to run twice.
cd "$(dirname "$0")/.."; run() { ps -eo args | grep -qxF "bash $1"; }
run scripts/disk_guard.sh || { rm -f logs/guard.log; setsid nohup bash scripts/disk_guard.sh > /dev/null 2>&1 < /dev/null & echo "guard started"; }
grep -q "CHAIN_END" logs/train_v5c.log 2>/dev/null || run logs/chain_v5c.sh || { setsid nohup bash -c 'echo $$ > logs/guard.pids; exec bash logs/chain_v5c.sh' >> logs/train_v5c.log 2>&1 < /dev/null & echo "training resumed"; }
[ -f logs/chain_t5.sh ] && { grep -qE "CHAIN_END|NO_PROGRESS" logs/train_t5.log || run logs/chain_t5.sh || { setsid nohup bash -c 'echo $$ > logs/guard.pids; exec bash logs/chain_t5.sh' >> logs/train_t5.log 2>&1 < /dev/null & echo "local teacher started"; }; }
[ -f logs/chain_s48.sh ] && { grep -qE "CHAIN_END|NO_PROGRESS" logs/train_s48.log || run logs/chain_s48.sh || { setsid nohup bash -c 'echo $$ > logs/guard.pids; exec bash logs/chain_s48.sh' >> logs/train_s48.log 2>&1 < /dev/null & echo "student started"; }; }
[ -f logs/KAGGLE_HOLD ] || grep -q "ALL_DONE\|V5_ERROR" logs/kaggle_watch5.log 2>/dev/null || run logs/kaggle_watch5.sh || { setsid nohup bash logs/kaggle_watch5.sh >> logs/kaggle_watch5.log 2>&1 < /dev/null & echo "Kaggle watcher started"; }
sleep 1; grep '"epoch"' logs/train_v5c.log | tail -1 | cut -c1-120; tail -1 logs/kaggle_watch5.log; grep '"epoch"' logs/train_t5.log | tail -1 | cut -c1-200
