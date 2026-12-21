#!/usr/bin/env bash
# Check LUMI active jobs, live GPU count, allocation balance, recent sacct exits, and latest steps in one SSH call.
set -euo pipefail

timeout 25 ssh lumi '
echo "=== Active SLURM Queue ==="
squeue -u "$USER" -o "%.10i %.10P %.16j %.4t %.10M %.4D %R"
active_nodes=$(squeue -u "$USER" -h -t R -o "%D" | awk "{s+=\$1} END {print s+0}")
echo "Active running GPUs: $((active_nodes * 8)) (${active_nodes} nodes)"

echo ""
echo "=== GPU Allocation Balance (cached) ==="
lumi-workspaces 2>/dev/null | grep -A 5 "State of the allocation" || true

echo ""
echo "=== Recent Jobs (last 24h) ==="
sacct -u "$USER" -S "$(date -d "24 hours ago" +%Y-%m-%dT%H:%M)" -X \
  --format=JobID,Partition,JobName%18,State%12,Elapsed,ExitCode -n

echo ""
echo "=== Active Job Progress ==="
for jid in $(squeue -u "$USER" -h -t R -o "%i"); do
  log=$(ls -1 /scratch/project_465003462/thalles/CAM/slurm-*-"${jid}".out 2>/dev/null | head -n 1 || true)
  if [ -n "$log" ]; then
    echo "--- Job $jid ($(basename "$log")) ---"
    grep "Training  \[" "$log" | tail -n 2 || tail -n 3 "$log"
  fi
done
'
