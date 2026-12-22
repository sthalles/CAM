#!/bin/bash
# Production OT-CAM training launcher on LUMI standard-g (default: 1 node / 8 GPUs) or multi-node when required.
# Minimum-GPU rule: allocate the fewest GPUs that fit global BS and VRAM (e.g., ViT-B/16 BS=1024 -> 1 node x 8 GPUs, bs=128).
# Usage:
#   sbatch --partition=standard-g --nodes=1 --time=2-00:00:00 scripts/lumi/train_cam.sbatch <RUN_NAME> <CONFIG_YAML> train.batch_size_per_gpu=128 [EXTRA_OPTS...]
#   sbatch --partition=standard-g --nodes=2 --time=36:00:00   scripts/lumi/train_cam.sbatch <RUN_NAME> <CONFIG_YAML> train.batch_size_per_gpu=64 [EXTRA_OPTS...]
#   sbatch --partition=small-g    --nodes=1 --mem=480G        scripts/lumi/train_cam.sbatch <RUN_NAME> <CONFIG_YAML> train.batch_size_per_gpu=128 [EXTRA_OPTS...]
#SBATCH --account=project_465003462
#SBATCH --partition=standard-g
#SBATCH --nodes=1
#SBATCH --gpus-per-node=8
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=56
#SBATCH --mem=0
#SBATCH --time=2-00:00:00
#SBATCH --job-name=ot-cam
#SBATCH --output=/scratch/project_465003462/thalles/CAM/slurm-%x-%j.out

set -euo pipefail

RUN_NAME=${1:?usage: sbatch train_cam.sbatch RUN_NAME CONFIG_YAML [EXTRA_OPTS...]}
CONFIG_FILE=${2:?usage: sbatch train_cam.sbatch RUN_NAME CONFIG_YAML [EXTRA_OPTS...]}
shift 2

module purge >/dev/null 2>&1 || true
module load Local-LAIF lumi-aif-singularity-bindings/1.0.1 >/dev/null 2>&1

SIF=/appl/local/laifs/containers/lumi-multitorch-u24r72f21m50t211-20261028_090706/lumi-multitorch-torch-u24r72f21m50t211-20261028_090706.sif
PROJECT_ROOT=/project/project_465003462/thalles
CODE="$PROJECT_ROOT/CAM"
OVERLAY="$PROJECT_ROOT/cam-env.sqsh"
OUT="/scratch/project_465003462/thalles/CAM/$RUN_NAME"

mkdir -p "$OUT"

MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)
MASTER_PORT=$((29500 + (SLURM_JOB_ID % 1000)))

export SINGULARITYENV_PYTHONPATH="$CODE:/user-software/lib/python3.12/site-packages"
export SINGULARITYENV_OMP_NUM_THREADS=1
export SINGULARITYENV_NCCL_SOCKET_IFNAME=hsn0,hsn1,hsn2,hsn3
export SINGULARITYENV_CXI_FORK_SAFE=1
export SINGULARITYENV_CXI_FORK_SAFE_HP=1
export SINGULARITYENV_FI_CXI_DISABLE_CQ_HUGETLB=1
export SINGULARITYENV_TORCH_NCCL_ASYNC_ERROR_HANDLING=1
export SINGULARITYENV_MIOPEN_USER_DB_PATH="/tmp/miopen-$USER-$SLURM_JOB_ID"
export SINGULARITYENV_MIOPEN_CUSTOM_CACHE_DIR="/tmp/miopen-$USER-$SLURM_JOB_ID"

echo "=== Training: $RUN_NAME | Nodes=$SLURM_NNODES ($((SLURM_NNODES * 8)) GPUs) | Config=$CONFIG_FILE | Out=$OUT ==="

srun --ntasks-per-node=1 --cpus-per-task=56 --gpus-per-node=8 bash -c "
  mkdir -p '/tmp/miopen-$USER-$SLURM_JOB_ID'
  singularity exec \
    -B '$OVERLAY:/user-software:image-src=/' \
    -B /project/project_465003462,/scratch/project_465003462 \
    '$SIF' bash -c \"
      cd '$CODE' && \
      python -m torch.distributed.run \
        --nnodes=\$SLURM_NNODES \
        --nproc_per_node=8 \
        --node_rank=\$SLURM_NODEID \
        --rdzv_id=$SLURM_JOB_ID \
        --rdzv_backend=c10d \
        --rdzv_endpoint=${MASTER_ADDR}:${MASTER_PORT} \
        -m cam.train.train \
        --config-file '$CONFIG_FILE' \
        --output-dir '$OUT' \
        $*
    \"
"

# Storage hygiene: once training completes cleanly and a final teacher checkpoint exists,
# remove the multi-GB FSDP2 resume shards (ckpt/) unless KEEP_FINAL_CKPT=1.
if [ "${KEEP_FINAL_CKPT:-0}" != "1" ] && [ -d "$OUT/ckpt" ]; then
  if [ -n "$(find "$OUT/eval" -name 'teacher_checkpoint.pth' -size +1M 2>/dev/null | head -n 1)" ]; then
    echo "=== Pruning FSDP2 resume shards ($OUT/ckpt) after clean completion ==="
    rm -rf "$OUT/ckpt"
  fi
fi
