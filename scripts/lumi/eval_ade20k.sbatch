#!/bin/bash
# Frozen ADE20K linear semantic segmentation on LUMI small-g (1 GPU, global BS = 16).
# Usage:
#   sbatch scripts/lumi/eval_ade20k.sbatch <EVAL_NAME> <CONFIG_YAML> <CKPT_PATH> [ADE20K_ROOT] [TOTAL_ITERS]
#SBATCH --account=project_465003462
#SBATCH --partition=small-g
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=7
#SBATCH --mem=60G
#SBATCH --time=06:00:00
#SBATCH --job-name=cam-eval-ade20k
#SBATCH --output=/scratch/project_465003462/thalles/CAM/slurm-%x-%j.out

set -euo pipefail

EVAL_NAME=${1:?usage: sbatch eval_ade20k.sbatch EVAL_NAME CONFIG_YAML CKPT_PATH [ADE20K_ROOT] [TOTAL_ITERS]}
CONFIG_FILE=${2:?missing CONFIG_YAML}
CKPT_PATH=${3:?missing CKPT_PATH}
ADE20K_ROOT=${4:-/scratch/project_465003462/thalles/data/ADEChallengeData2016}
TOTAL_ITERS=${5:-40000}

if [ ! -f "$ADE20K_ROOT/ADE20K_object150_train.txt" ] || [ ! -f "$ADE20K_ROOT/ADE20K_object150_val.txt" ]; then
  echo "ERROR: ADE20K split lists missing in $ADE20K_ROOT." >&2
  echo "       Stage lists once with: python -m cam.eval.generate_ade20k_lists --root '$ADE20K_ROOT'" >&2
  exit 1
fi

# shellcheck source=scripts/lumi/_common_env.sh
source /project/project_465003462/thalles/CAM/scripts/lumi/_common_env.sh

OUT="/scratch/project_465003462/thalles/CAM/eval/$EVAL_NAME/ade20k"
mkdir -p "$OUT"

GLOBAL_BS=16
BS_PER_GPU=$((GLOBAL_BS / NPROC))
echo "=== Frozen ADE20K Linear Seg Eval: $EVAL_NAME | GPUs=$NPROC | BS=${BS_PER_GPU}x${NPROC}=${GLOBAL_BS} | Root=$ADE20K_ROOT ==="

singularity exec \
  -B "$OVERLAY:/user-software:image-src=/" \
  -B /project/project_465003462,/scratch/project_465003462 \
  "$SIF" bash -c "
    set -euo pipefail
    cd '$CODE'
    python -m torch.distributed.run \
      --nnodes=1 \
      --nproc_per_node=$NPROC \
      --rdzv_id=${SLURM_JOB_ID} \
      --rdzv_backend=c10d \
      --rdzv_endpoint=${MASTER_ADDR}:${MASTER_PORT} \
      -m cam.eval.segmentation \
      --config-file '$CONFIG_FILE' \
      --pretrained-weights '$CKPT_PATH' \
      --data-root '$ADE20K_ROOT' \
      --output-dir '$OUT' \
      --batch-size $BS_PER_GPU \
      --total-iters $TOTAL_ITERS
  "

cat "$OUT/results-semantic-segmentation.csv" || true
