#!/usr/bin/env bash
# After a PC or WSL restart: training + disk guard (main checkout, from the last saved epoch) and the CPU queue (this worktree). Safe to run twice: nothing that is alive is started again.
W="$(cd "$(dirname "$0")/.." && pwd)"; M=$HOME/mini/SkinNova/skinnova; log=$M/logs/queue_v6.log
echo "== training"; ( cd "$M" && bash scripts/resume_v5.sh )
echo "== queue"
if [ -f "$W/reports/v6/big_ladder.json" ]; then echo "queue finished: not started"; elif flock -n "$HOME/skinnova-data/data/processed/v6/queue.lock" true; then ( cd "$W" && setsid nohup bash scripts/queue_v6.sh >> "$log" 2>&1 < /dev/null & ); sleep 2; echo "queue started"; else echo "queue already running"; fi
echo "== state"; tail -1 "$log"; sleep 20
ps -eo args | grep -qxF "bash scripts/disk_guard.sh" && echo "alive: disk guard" || echo "NOT RUNNING: disk guard"
for c in "$M"/logs/chain_*.sh; do n=$(basename "$c" .sh); n=${n#chain_}; l=$(ls "$M/logs/train_$n.log" 2>/dev/null); ps -eo args | grep -qxF "bash logs/chain_$n.sh" && { echo "alive: $n"; continue; }; [ -n "$l" ] && grep -qE "CHAIN_END|NO_PROGRESS" "$l" && echo "ended: $n" || echo "not running, no end marker: $n"; done
grep -c '"epoch"' "$M/logs/train_t5.log" | sed 's/$/ epochs saved/'; df -BM --output=avail /mnt/c | tail -1 | sed 's/^/C: free/'
echo "keep this window open: WSL can stop when no window is left"
