#!/usr/bin/env bash
# kills the process groups listed in logs/guard.pids when free space drops below 2 GB on the WSL disk (/) or on the Windows drive that holds it.
# Since 2026-12-06 the distro (Ubuntu-22.04-K) lives on K:, so C: no longer matters here; override with GUARD_HOST=/mnt/x.
cd "$(dirname "$0")/.."
host=${GUARD_HOST:-/mnt/k}
while sleep 5; do
  f=$(df -BM --output=avail / | tail -1 | tr -dc 0-9)
  [ -d "$host" ] && { h=$(df -BM --output=avail "$host" | tail -1 | tr -dc 0-9); [ "$h" -lt "$f" ] && f=$h; }
  if [ "$f" -lt 2000 ]; then echo "$(date +%T) LOW_DISK ${f}M" >> logs/guard.log
    while read -r p; do kill -- -"$p" 2>/dev/null; done < logs/guard.pids; exit 1; fi; done
