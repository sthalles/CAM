#!/usr/bin/env bash
# Fast single-command status check across all reachable clusters (LUMI, Olivia, Fox).
# Safely skips any cluster whose ControlMaster socket is closed (never blocks on auth).
set -euo pipefail

if [ -S "$HOME/.ssh/lumi-ctrl" ]; then
  echo "==================== LUMI ===================="
  timeout 20 ssh -o BatchMode=yes lumi "
    squeue -u \$USER -o '%.10i %.12P %.14j %.4t %.10M %.10l %.4D %R'
    du -sh /scratch/project_465003462/thalles/CAM 2>/dev/null || true
  " || echo "[WARN] LUMI check timed out"
else
  echo "=== LUMI: socket closed (~/.ssh/lumi-ctrl) ==="
fi

if [ -S "$HOME/.ssh/olivia-ctrl" ]; then
  echo "=================== OLIVIA ==================="
  timeout 25 ssh -o BatchMode=yes -S "$HOME/.ssh/olivia-ctrl" thalva@olivia.sigma2.no "
    squeue -u \$USER -o '%.10i %.10P %.14j %.4t %.10M %.10l %R'
    sacct -u \$USER --starttime=now-24hours -X -n -o JobID,JobName%16,State%12,Elapsed | grep -vE 'RUNNING|PENDING' || true
    for d in /cluster/work/projects/nn8104k/silvatha/methods/ot_cam/*/; do
      [ -f \"\${d}logs/log.txt\" ] || continue
      echo \"--- \$(basename \"\$d\") ---\"
      tail -n 1 \"\${d}logs/log.txt\"
    done
    du -sh /cluster/work/projects/nn8104k/silvatha/methods/ot_cam 2>/dev/null || true
  " || echo "[WARN] Olivia check timed out"
else
  echo "=== OLIVIA: socket closed (~/.ssh/olivia-ctrl) ==="
fi

if [ -S "$HOME/.ssh/fox-ctrl" ]; then
  echo "==================== FOX ====================="
  timeout 20 ssh -o BatchMode=yes -S "$HOME/.ssh/fox-ctrl" ec-thallesss@fox.educloud.no "
    squeue -u \$USER -o '%.10i %.10P %.16j %.4t %.10M %.10l %.18b %R'
    sacct -u \$USER --starttime=now-24hours -X -n -o JobID,JobName%16,State%12,Elapsed | grep -vE 'RUNNING|PENDING' || true
    for f in /fp/projects01/ec35/homes/ec-thallesss/representation_learning/src/methods/OT-CAM/runs/eval_*/*/*.csv; do
      [ -f \"\$f\" ] || continue
      echo \"--- \${f#*runs/} ---\"
      cat \"\$f\"
    done
  " || echo "[WARN] Fox check timed out"
else
  echo "=== FOX: socket closed (~/.ssh/fox-ctrl) ==="
fi
