#!/bin/bash -l
# Run OT-CAM unit tests (plus ruff/mypy when present in cam-env.sqsh) inside LUMI's LAIF PyTorch container.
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
  "$SIF" bash -c "
    set -euo pipefail
    cd '$CODE'
    if python -c 'import ruff' 2>/dev/null; then
      python -m ruff check cam/layers/base.py cam/layers/memory.py cam/layers/cam_head.py cam/train/cam_meta_arch.py cam/loss/ibot_patch_loss.py cam/data/datasets/image_net_quix.py cam/fsdp/ac_compile_parallelize.py cam/eval/metrics/classification.py cam/eval/segmentation.py cam/eval/depth/train.py cam/eval/davis.py cam/eval/retrieval.py cam/eval/transfer.py cam/eval/generate_ade20k_lists.py cam/tests/ scripts/lumi/validate_nonuniform_datasets.py
    else
      echo '[NOTE] ruff not in mounted cam-env.sqsh (rebuild via scripts/lumi/build_env.sh between SLURM runs).'
    fi
    if python -c 'import mypy' 2>/dev/null; then
      python -m mypy --follow-imports=silent cam/layers/cam_head.py cam/loss/ibot_patch_loss.py cam/data/datasets/image_net_quix.py cam/eval/segmentation.py cam/eval/davis.py cam/eval/retrieval.py cam/eval/transfer.py cam/eval/generate_ade20k_lists.py scripts/lumi/validate_nonuniform_datasets.py
    else
      echo '[NOTE] mypy not in mounted cam-env.sqsh (rebuild via scripts/lumi/build_env.sh between SLURM runs).'
    fi
    python -m pytest -q cam/tests/
  "
