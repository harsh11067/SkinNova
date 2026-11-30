#!/usr/bin/env bash
# After a PC or WSL restart: training + disk guard (main checkout, from the last saved epoch) and the CPU queue (this worktree). Safe to run twice: nothing that is alive is started again.
W="$(cd "$(dirname "$0")/.." && pwd)"; M=$HOME/mini/SkinNova/skinnova; log=$M/logs/queue_v6.log
echo "== training"; ( cd "$M" && bash scripts/resume_v5.sh )
echo "== queue"
if flock -n "$HOME/skinnova-data/data/processed/v6/queue.lock" true; then ( cd "$W" && setsid nohup bash scripts/queue_v6.sh >> "$log" 2>&1 < /dev/null & ); sleep 2; echo "queue started"; else echo "queue already running"; fi
echo "== state"; tail -1 "$log"; sleep 20
for p in "bash logs/chain_t5.sh" "bash scripts/disk_guard.sh" "bash scripts/queue_v6.sh"; do ps -eo args | grep -qxF "$p" && echo "alive: $p" || echo "NOT RUNNING: $p"; done
grep -c '"epoch"' "$M/logs/train_t5.log" | sed 's/$/ epochs saved/'; df -BM --output=avail /mnt/c | tail -1 | sed 's/^/C: free/'
echo "keep this window open: WSL can stop when no window is left"
