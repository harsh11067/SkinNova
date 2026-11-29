#!/usr/bin/env bash
# kills the fetch/pipeline processes listed in logs/guard.pids when C: (holds the WSL disk) drops below 3 GB
cd "$(dirname "$0")/.."
while sleep 5; do f=$(df -BM --output=avail /mnt/c | tail -1 | tr -dc 0-9)
  if [ "$f" -lt 2000 ]; then echo "$(date +%T) LOW_DISK ${f}M" >> logs/guard.log
    while read -r p; do kill -- -"$p" 2>/dev/null; done < logs/guard.pids; exit 1; fi; done
