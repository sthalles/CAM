#!/bin/bash
# Frozen 8-dataset Transfer Learning evaluation on LUMI small-g (1 GPU).
# Usage:
#   sbatch scripts/lumi/eval_transfer.sbatch <EVAL_NAME> <CONFIG_YAML> <CKPT_PATH> [TRANSFER_ROOT] [DATASETS...]
#SBATCH --account=project_465003462
#SBATCH --partition=small-g
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=7
#SBATCH --mem=60G
#SBATCH --time=04:00:00
#SBATCH --job-name=cam-eval-xfer
#SBATCH --output=/scratch/project_465003462/thalles/CAM/slurm-%x-%j.out

set -euo pipefail

EVAL_NAME=${1:?usage: sbatch eval_transfer.sbatch EVAL_NAME CONFIG_YAML CKPT_PATH [TRANSFER_ROOT] [DATASETS...]}
CONFIG_FILE=${2:?missing CONFIG_YAML}
CKPT_PATH=${3:?missing CKPT_PATH}
TRANSFER_ROOT=${4:-/scratch/project_465003462/thalles/data/transfer}
shift $(( $# >= 4 ? 4 : $# ))

DATASETS_ARGS=""
if [ $# -gt 0 ]; then
  DATASETS_ARGS="--datasets $*"
fi

# shellcheck source=scripts/lumi/_common_env.sh
source /project/project_465003462/thalles/CAM/scripts/lumi/_common_env.sh

OUT="/scratch/project_465003462/thalles/CAM/eval/$EVAL_NAME/transfer"
mkdir -p "$OUT"

echo "=== Frozen Transfer Eval: $EVAL_NAME | Root=$TRANSFER_ROOT | Ckpt=$CKPT_PATH ==="

singularity exec \
  -B "$OVERLAY:/user-software:image-src=/" \
  -B /project/project_465003462,/scratch/project_465003462 \
  "$SIF" bash -c "
    set -euo pipefail
    cd '$CODE'
    python -m torch.distributed.run \
      --nnodes=1 \
      --nproc_per_node=1 \
      --rdzv_id=${SLURM_JOB_ID} \
      --rdzv_backend=c10d \
      --rdzv_endpoint=${MASTER_ADDR}:${MASTER_PORT} \
      -m cam.eval.transfer \
      --config-file '$CONFIG_FILE' \
      --pretrained-weights '$CKPT_PATH' \
      --data-root '$TRANSFER_ROOT' \
      --output-dir '$OUT' \
      $DATASETS_ARGS
  "

cat "$OUT/results-transfer.csv" || true
