#!/bin/bash
# Frozen NYU Depth v2 linear depth estimation on LUMI small-g (1 GPU, global BS = 16).
# Usage:
#   sbatch scripts/lumi/eval_depth_nyu.sbatch <EVAL_NAME> <CONFIG_YAML> <CKPT_PATH> [NYU_ROOT] [TOTAL_ITER]
#SBATCH --account=project_465003462
#SBATCH --partition=small-g
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=7
#SBATCH --mem=60G
#SBATCH --time=06:00:00
#SBATCH --job-name=cam-eval-nyu
#SBATCH --output=/scratch/project_465003462/thalles/CAM/slurm-%x-%j.out

set -euo pipefail

EVAL_NAME=${1:?usage: sbatch eval_depth_nyu.sbatch EVAL_NAME CONFIG_YAML CKPT_PATH [NYU_ROOT] [TOTAL_ITER]}
CONFIG_FILE=${2:?missing CONFIG_YAML}
CKPT_PATH=${3:?missing CKPT_PATH}
NYU_ROOT=${4:-/scratch/project_465003462/thalles/data/NYU}
TOTAL_ITER=${5:-38400}

if [ ! -f "$NYU_ROOT/nyu_train.txt" ]; then
  echo "ERROR: NYU Depth dataset not staged at $NYU_ROOT (missing nyu_train.txt)." >&2
  exit 1
fi

# shellcheck source=scripts/lumi/_common_env.sh
source /project/project_465003462/thalles/CAM/scripts/lumi/_common_env.sh

OUT="/scratch/project_465003462/thalles/CAM/eval/$EVAL_NAME/nyu_depth"
mkdir -p "$OUT"

GLOBAL_BS=16
BS_PER_GPU=$((GLOBAL_BS / NPROC))
echo "=== Frozen NYU Depth Eval: $EVAL_NAME | GPUs=$NPROC | BS=${BS_PER_GPU}x${NPROC}=${GLOBAL_BS} | Root=$NYU_ROOT | Ckpt=$CKPT_PATH ==="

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
      -m cam.eval.depth.run \
      config=cam/eval/depth/configs/config-nyu.yaml \
      model.config_file='$CONFIG_FILE' \
      model.pretrained_weights='$CKPT_PATH' \
      datasets.root='$NYU_ROOT' \
      bs=$BS_PER_GPU \
      n_gpus=$NPROC \
      scheduler.total_iter=$TOTAL_ITER \
      output_dir='$OUT'
  "

cat "$OUT/results-depth.csv" || true
