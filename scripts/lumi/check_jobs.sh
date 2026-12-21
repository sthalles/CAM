#!/usr/bin/env bash
# Check LUMI active jobs, recent sacct completions/failures, and latest training steps in one SSH call.
set -euo pipefail

timeout 25 ssh lumi '
echo "=== Active SLURM Queue ==="
squeue -u "$USER" -o "%.10i %.10P %.16j %.4t %.10M %.4D %R"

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
