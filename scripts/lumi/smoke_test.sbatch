#!/bin/bash
# Multi-node OT-CAM debug smoke test on LUMI dev-g (supports 8 / 16 / 32 GPUs via --nodes=1|2|4).
# Usage:
#   sbatch --nodes=2 scripts/lumi/smoke_test.sbatch smoke_16gpu
#   sbatch --nodes=4 scripts/lumi/smoke_test.sbatch smoke_32gpu
#SBATCH --account=project_465003462
#SBATCH --partition=dev-g
#SBATCH --nodes=2
#SBATCH --gpus-per-node=8
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=56
#SBATCH --mem=480G
#SBATCH --time=00:25:00
#SBATCH --job-name=cam-smoke
#SBATCH --output=/scratch/project_465003462/thalles/CAM/slurm-%x-%j.out

set -euo pipefail

RUN_NAME=${1:-smoke_${SLURM_NNODES}n}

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

echo "=== Smoke Test: $RUN_NAME | Nodes=$SLURM_NNODES ($((SLURM_NNODES * 8)) GPUs) | Master=$MASTER_ADDR:$MASTER_PORT ==="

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
        --config-file cam/configs/train/ot_cam_vitb_100ep_lumi.yaml \
        --output-dir '$OUT' \
        --no-resume \
        optim.epochs=1 \
        optim.warmup_epochs=0 \
        optim.freeze_last_layer_epochs=0 \
        teacher.warmup_teacher_temp_epochs=1 \
        train.OFFICIAL_EPOCH_LENGTH=10 \
        train.batch_size_per_gpu=32 \
        checkpointing.period=10 \
        evaluation.eval_period_iterations=0 \
        global_memory.target_update_size=256 \
        local_memory.target_update_size=256
    \"
"
