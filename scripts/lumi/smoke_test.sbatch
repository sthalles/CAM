#!/bin/bash
# Short 1-node (8 MI250X GCDs) smoke test of OT-CAM on LUMI dev-g with ImageNetQuix.
#SBATCH --account=project_465003462
#SBATCH --partition=dev-g
#SBATCH --nodes=1
#SBATCH --gpus-per-node=8
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=56
#SBATCH --mem=480G
#SBATCH --time=00:25:00
#SBATCH --job-name=cam-smoke
#SBATCH --output=/scratch/project_465003462/thalles/CAM/smoke_test/slurm-%j.out

set -euo pipefail

module purge >/dev/null 2>&1 || true
module load Local-LAIF lumi-aif-singularity-bindings/1.0.1 >/dev/null 2>&1

SIF=/appl/local/laifs/containers/lumi-multitorch-u24r72f21m50t211-20261028_090706/lumi-multitorch-torch-u24r72f21m50t211-20261028_090706.sif
PROJECT_ROOT=/project/project_465003462/thalles
CODE="$PROJECT_ROOT/CAM"
OVERLAY="$PROJECT_ROOT/cam-env.sqsh"
OUT="/scratch/project_465003462/thalles/CAM/smoke_test"

mkdir -p "$OUT" "/tmp/miopen-$USER"

export SINGULARITYENV_PYTHONPATH="$CODE:/user-software/lib/python3.12/site-packages"
export SINGULARITYENV_OMP_NUM_THREADS=1
export SINGULARITYENV_MIOPEN_USER_DB_PATH="/tmp/miopen-$USER"
export SINGULARITYENV_MIOPEN_CUSTOM_CACHE_DIR="/tmp/miopen-$USER"

srun --ntasks=1 --cpus-per-task=56 --gpus-per-node=8 \
  singularity exec \
    -B "$OVERLAY:/user-software:image-src=/" \
    -B /project/project_465003462,/scratch/project_465003462 \
    "$SIF" bash -c "
      cd '$CODE' && \
      python -m torch.distributed.run --standalone --nnodes=1 --nproc_per_node=8 \
        -m cam.train.train \
        --config-file cam/configs/train/ot_cam_vitb_100ep_lumi.yaml \
        --output-dir '$OUT' \
        --no-resume \
        optim.epochs=1 \
        train.OFFICIAL_EPOCH_LENGTH=25 \
        train.batch_size_per_gpu=32 \
        checkpointing.period=25 \
        evaluation.eval_period_iterations=0 \
        global_memory.target_update_size=256 \
        local_memory.target_update_size=256
    "
