#!/bin/bash
# Frozen DAVIS 2017 semi-supervised video object segmentation on LUMI small-g (1 GPU).
# Usage:
#   sbatch scripts/lumi/eval_davis.sbatch <EVAL_NAME> <CONFIG_YAML> <CKPT_PATH> [DAVIS_ROOT]
#SBATCH --account=project_465003462
#SBATCH --partition=small-g
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=7
#SBATCH --mem=60G
#SBATCH --time=02:00:00
#SBATCH --job-name=cam-eval-davis
#SBATCH --output=/scratch/project_465003462/thalles/CAM/slurm-%x-%j.out

set -euo pipefail

EVAL_NAME=${1:?usage: sbatch eval_davis.sbatch EVAL_NAME CONFIG_YAML CKPT_PATH [DAVIS_ROOT]}
CONFIG_FILE=${2:?missing CONFIG_YAML}
CKPT_PATH=${3:?missing CKPT_PATH}
DAVIS_ROOT=${4:-/scratch/project_465003462/thalles/data/DAVIS}

if [ ! -f "$DAVIS_ROOT/ImageSets/2017/val.txt" ]; then
  echo "ERROR: DAVIS 2017 dataset not staged at $DAVIS_ROOT." >&2
  exit 1
fi

module purge >/dev/null 2>&1 || true
module load Local-LAIF lumi-aif-singularity-bindings/1.0.1 >/dev/null 2>&1

SIF=/appl/local/laifs/containers/lumi-multitorch-u24r72f21m50t211-20261028_090706/lumi-multitorch-torch-u24r72f21m50t211-20261028_090706.sif
PROJECT_ROOT=/project/project_465003462/thalles
CODE="$PROJECT_ROOT/CAM"
OVERLAY="$PROJECT_ROOT/cam-env.sqsh"
OUT="/scratch/project_465003462/thalles/CAM/eval/$EVAL_NAME/davis2017"

mkdir -p "$OUT" "/tmp/miopen-$USER-$SLURM_JOB_ID"

export SINGULARITYENV_PYTHONPATH="$CODE:/user-software/lib/python3.12/site-packages"
export SINGULARITYENV_OMP_NUM_THREADS=1
export SINGULARITYENV_MIOPEN_USER_DB_PATH="/tmp/miopen-$USER-$SLURM_JOB_ID"
export SINGULARITYENV_MIOPEN_CUSTOM_CACHE_DIR="/tmp/miopen-$USER-$SLURM_JOB_ID"

echo "=== Frozen DAVIS 2017 Eval: $EVAL_NAME | Root=$DAVIS_ROOT | Ckpt=$CKPT_PATH ==="

singularity exec \
  -B "$OVERLAY:/user-software:image-src=/" \
  -B /project/project_465003462,/scratch/project_465003462 \
  "$SIF" bash -c "
    set -euo pipefail
    cd '$CODE'
    python -m cam.eval.davis \
      --config-file '$CONFIG_FILE' \
      --pretrained-weights '$CKPT_PATH' \
      --data-root '$DAVIS_ROOT' \
      --output-dir '$OUT'
  "

cat "$OUT/results-davis2017.csv" || true
