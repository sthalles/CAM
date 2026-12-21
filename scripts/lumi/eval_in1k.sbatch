#!/bin/bash
# Frozen ImageNet-1K k-NN and Linear probing on LUMI small-g (<=8 GPUs).
# Usage:
#   sbatch scripts/lumi/eval_in1k.sbatch <EVAL_NAME> <CONFIG_YAML> <CKPT_PATH> [LINEAR_EPOCHS] [LINEAR_EPOCH_LENGTH]
#SBATCH --account=project_465003462
#SBATCH --partition=small-g
#SBATCH --nodes=1
#SBATCH --gpus-per-node=8
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=56
#SBATCH --mem=480G
#SBATCH --time=06:00:00
#SBATCH --job-name=cam-eval-in1k
#SBATCH --output=/scratch/project_465003462/thalles/CAM/slurm-%x-%j.out

set -euo pipefail

EVAL_NAME=${1:?usage: sbatch eval_in1k.sbatch EVAL_NAME CONFIG_YAML CKPT_PATH [LINEAR_EPOCHS] [LINEAR_EPOCH_LENGTH]}
CONFIG_FILE=${2:?missing CONFIG_YAML}
CKPT_PATH=${3:?missing CKPT_PATH}
LINEAR_EPOCHS=${4:-10}
LINEAR_EPOCH_LENGTH=${5:-1250}

TRAIN_DATASET="ImageNetQuix:split=TRAIN:root=/scratch/project_465003462/data/IN1k"
VAL_DATASET="ImageNetQuix:split=VAL:root=/scratch/project_465003462/data/IN1k"

module purge >/dev/null 2>&1 || true
module load Local-LAIF lumi-aif-singularity-bindings/1.0.1 >/dev/null 2>&1

SIF=/appl/local/laifs/containers/lumi-multitorch-u24r72f21m50t211-20261028_090706/lumi-multitorch-torch-u24r72f21m50t211-20261028_090706.sif
PROJECT_ROOT=/project/project_465003462/thalles
CODE="$PROJECT_ROOT/CAM"
OVERLAY="$PROJECT_ROOT/cam-env.sqsh"
OUT="/scratch/project_465003462/thalles/CAM/eval/$EVAL_NAME"
KNN_OUT="$OUT/knn"
LIN_OUT="$OUT/linear"

mkdir -p "$KNN_OUT" "$LIN_OUT" "/tmp/miopen-$USER-$SLURM_JOB_ID"

MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)
MASTER_PORT_KNN=$((29500 + (SLURM_JOB_ID % 1000)))
MASTER_PORT_LIN=$((MASTER_PORT_KNN + 1))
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

echo "=== Frozen IN-1K Eval: $EVAL_NAME | GPUs=$NPROC | Ckpt=$CKPT_PATH ==="

singularity exec \
  -B "$OVERLAY:/user-software:image-src=/" \
  -B /project/project_465003462,/scratch/project_465003462 \
  "$SIF" bash -c "
    set -euo pipefail
    cd '$CODE'

    echo '--- [1/2] Running frozen ImageNet-1K k-NN evaluation ---'
    python -m torch.distributed.run \
      --nnodes=1 \
      --nproc_per_node=$NPROC \
      --rdzv_id=${SLURM_JOB_ID}01 \
      --rdzv_backend=c10d \
      --rdzv_endpoint=${MASTER_ADDR}:${MASTER_PORT_KNN} \
      -m cam.eval.knn \
      model.config_file='$CONFIG_FILE' \
      model.pretrained_weights='$CKPT_PATH' \
      train.dataset='$TRAIN_DATASET' \
      train.batch_size=256 \
      train.num_workers=6 \
      train.ks=[10,20] \
      eval.test_dataset='$VAL_DATASET' \
      eval.num_workers=6 \
      output_dir='$KNN_OUT'

    echo '--- [2/2] Running frozen ImageNet-1K Linear evaluation ---'
    python -m torch.distributed.run \
      --nnodes=1 \
      --nproc_per_node=$NPROC \
      --rdzv_id=${SLURM_JOB_ID}02 \
      --rdzv_backend=c10d \
      --rdzv_endpoint=${MASTER_ADDR}:${MASTER_PORT_LIN} \
      -m cam.eval.linear \
      model.config_file='$CONFIG_FILE' \
      model.pretrained_weights='$CKPT_PATH' \
      train.dataset='$TRAIN_DATASET' \
      train.val_dataset='$VAL_DATASET' \
      train.batch_size=128 \
      train.num_workers=6 \
      train.epochs=$LINEAR_EPOCHS \
      train.epoch_length=$LINEAR_EPOCH_LENGTH \
      train.resume=false \
      eval.batch_size=256 \
      eval.num_workers=6 \
      output_dir='$LIN_OUT'
  "

echo "=== Completed Frozen IN-1K Eval: $OUT ==="
cat "$KNN_OUT/results-knn.csv" || true
cat "$LIN_OUT/results-linear.csv" || true
