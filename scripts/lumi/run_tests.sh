#!/bin/bash -l
# Run OT-CAM unit tests inside LUMI's LAIF PyTorch container + cam-env.sqsh overlay.
set -euo pipefail

module purge >/dev/null 2>&1 || true
module load Local-LAIF lumi-aif-singularity-bindings/1.0.1 >/dev/null 2>&1

SIF=/appl/local/laifs/containers/lumi-multitorch-u24r72f21m50t211-20261028_090706/lumi-multitorch-torch-u24r72f21m50t211-20261028_090706.sif
PROJECT_ROOT=/project/project_465003462/thalles
CODE="$PROJECT_ROOT/CAM"
OVERLAY="$PROJECT_ROOT/cam-env.sqsh"

export SINGULARITYENV_PYTHONPATH="$CODE:/user-software/lib/python3.12/site-packages"

singularity exec \
  -B "$OVERLAY:/user-software:image-src=/" \
  -B /project/project_465003462,/scratch/project_465003462 \
  "$SIF" bash -c "cd '$CODE' && python cam/tests/test_ot_cam.py"
