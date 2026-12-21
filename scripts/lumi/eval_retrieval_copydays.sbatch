#!/bin/bash
# Frozen ROxford5k / RParis6k retrieval and INRIA Copydays Strong copy detection on LUMI small-g (1 GPU).
# Usage:
#   sbatch scripts/lumi/eval_retrieval_copydays.sbatch <EVAL_NAME> <CONFIG_YAML> <CKPT_PATH> [RETRIEVAL_ROOT] [COPYDAYS_ROOT]
#SBATCH --account=project_465003462
#SBATCH --partition=small-g
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=7
#SBATCH --mem=60G
#SBATCH --time=02:00:00
#SBATCH --job-name=cam-eval-ret
#SBATCH --output=/scratch/project_465003462/thalles/CAM/slurm-%x-%j.out

set -euo pipefail

EVAL_NAME=${1:?usage: sbatch eval_retrieval_copydays.sbatch EVAL_NAME CONFIG_YAML CKPT_PATH [RETRIEVAL_ROOT] [COPYDAYS_ROOT]}
CONFIG_FILE=${2:?missing CONFIG_YAML}
CKPT_PATH=${3:?missing CKPT_PATH}
RETRIEVAL_ROOT=${4:-/scratch/project_465003462/thalles/data/retrieval}
COPYDAYS_ROOT=${5:-/scratch/project_465003462/thalles/data/copydays}

# shellcheck source=scripts/lumi/_common_env.sh
source /project/project_465003462/thalles/CAM/scripts/lumi/_common_env.sh

OUT="/scratch/project_465003462/thalles/CAM/eval/$EVAL_NAME/retrieval"
mkdir -p "$OUT"

echo "=== Frozen Retrieval & Copydays Eval: $EVAL_NAME | Ckpt=$CKPT_PATH ==="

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
      -m cam.eval.retrieval \
      --config-file '$CONFIG_FILE' \
      --pretrained-weights '$CKPT_PATH' \
      --retrieval-root '$RETRIEVAL_ROOT' \
      --copydays-root '$COPYDAYS_ROOT' \
      --output-dir '$OUT'
  "

cat "$OUT/results-retrieval.csv" || true
