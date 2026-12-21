#!/bin/bash
# Frozen NYU Depth v2 linear depth estimation on LUMI small-g (<=8 GPUs).
# Usage:
#   sbatch scripts/lumi/eval_depth_nyu.sbatch <EVAL_NAME> <CONFIG_YAML> <CKPT_PATH> [NYU_ROOT] [TOTAL_ITER]
#SBATCH --account=project_465003462
#SBATCH --partition=small-g
#SBATCH --nodes=1
#SBATCH --gpus-per-node=8
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=56
#SBATCH --mem=480G
#SBATCH --time=04:00:00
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

module purge >/dev/null 2>&1 || true
module load Local-LAIF lumi-aif-singularity-bindings/1.0.1 >/dev/null 2>&1

SIF=/appl/local/laifs/containers/lumi-multitorch-u24r72f21m50t211-20261028_090706/lumi-multitorch-torch-u24r72f21m50t211-20261028_090706.sif
PROJECT_ROOT=/project/project_465003462/thalles
CODE="$PROJECT_ROOT/CAM"
OVERLAY="$PROJECT_ROOT/cam-env.sqsh"
OUT="/scratch/project_465003462/thalles/CAM/eval/$EVAL_NAME/nyu_depth"

mkdir -p "$OUT" "/tmp/miopen-$USER-$SLURM_JOB_ID"

MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)
MASTER_PORT=$((29500 + (SLURM_JOB_ID % 1000)))
NPROC=${SLURM_GPUS_ON_NODE:-8}

export SINGULARITYENV_PYTHONPATH="$CODE:/user-software/lib/python3.12/site-packages"
export SINGULARITYENV_OMP_NUM_THREADS=1
export SINGULARITYENV_NCCL_SOCKET_IFNAME=hsn0,hsn1,hsn2,hsn3
export SINGULARITYENV_CXI_FORK_SAFE=1
export SINGULARITYENV_CXI_FORK_SAFE_HP=1
export SINGULARITYENV_FI_CXI_DISABLE_CQ_HUGETLB=1
export SINGULARITYENV_TORCH_NCCL_ASYNC_ERROR_HANDLING=1
export SINGULARITYENV_MIOPEN_USER_DB_PATH="/tmp/miopen-$USER-$SLURM_JOB_ID"
export SINGULARITYENV_MIOPEN_CUSTOM_CACHE_DIR="/tmp/miopen-$USER-$SLURM_JOB_ID"

echo "=== Frozen NYU Depth Eval: $EVAL_NAME | GPUs=$NPROC | Root=$NYU_ROOT | Ckpt=$CKPT_PATH ==="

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
      n_gpus=$NPROC \
      scheduler.total_iter=$TOTAL_ITER \
      output_dir='$OUT'
  "

cat "$OUT/results-depth.csv" || true
