#!/usr/bin/env bash
# Frozen ADE20K linear semantic segmentation on Fox (ec35 / accel, 1 GPU).
# Preserves exact DINOv3 / prior CAM global batch size = 16 (1 GPU x 16 = 2 x 8)
# across 40,000 iterations with WarmupOneCycleLR (warmup=1,500) and sliding-window eval.
# Frozen ViT-B/16 + linear head fits comfortably in ~8 GB VRAM on a single GPU.
#
# Usage:
#   sbatch scripts/fox/eval_ade20k.sbatch <EVAL_NAME> <CONFIG_YAML> <CKPT_PATH> [TOTAL_ITERS]
#SBATCH --job-name=cam_ade20k
#SBATCH --account=ec35
#SBATCH --partition=accel
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --time=06:00:00
#SBATCH --output=runs/slurm_ade20k_%x_%j.log

set -euo pipefail

EVAL_NAME=${1:?Usage: sbatch $0 <EVAL_NAME> <CONFIG_YAML> <CKPT_PATH> [TOTAL_ITERS]}
CONFIG_FILE=${2:?Missing CONFIG_YAML}
CKPT_PATH=${3:?Missing CKPT_PATH}
TOTAL_ITERS=${4:-40000}

REPO_DIR="/fp/projects01/ec35/homes/ec-thallesss/representation_learning/src/methods/OT-CAM"
ADE20K_ROOT="/fp/projects01/ec35/data/ADEChallengeData2016"
OUT_DIR="${REPO_DIR}/runs/eval_${EVAL_NAME}/ade20k"

if [ ! -f "${ADE20K_ROOT}/ADE20K_object150_train.txt" ] || [ ! -f "${ADE20K_ROOT}/ADE20K_object150_val.txt" ]; then
  echo "ERROR: ADE20K split lists missing in ${ADE20K_ROOT}." >&2
  exit 1
fi

export PATH="/fp/homes01/u01/ec-thallesss/.conda/envs/pt2/bin:${PATH}"
export PYTHONPATH="${REPO_DIR}:${PYTHONPATH:-}"
export NCCL_IB_DISABLE="${NCCL_IB_DISABLE:-1}"
export OMP_NUM_THREADS=1

# Disable NCCL P2P on non-H100/H200 GPUs (Fox RTX 3090 / A100 / A40 / L40S)
GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -n 1 || true)
if ! echo "${GPU_NAME}" | grep -qiE "H100|H200"; then
  export NCCL_P2P_DISABLE="${NCCL_P2P_DISABLE:-1}"
fi

cd "${REPO_DIR}"
mkdir -p "${OUT_DIR}"

pick_free_port() {
  python -c 'import socket; s = socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1]); s.close()'
}

NPROC=${SLURM_GPUS_ON_NODE:-1}
GLOBAL_BS=16
BS_PER_GPU=$((GLOBAL_BS / NPROC))
PORT=$(pick_free_port)

echo "=== Fox Frozen ADE20K Eval: ${EVAL_NAME} | GPUs=${NPROC} (${GPU_NAME}) | BS=${BS_PER_GPU}x${NPROC}=${GLOBAL_BS} | Port=${PORT} ==="

torchrun --nproc_per_node="${NPROC}" --master_port="${PORT}" -m cam.eval.segmentation \
  --config-file "${CONFIG_FILE}" \
  --pretrained-weights "${CKPT_PATH}" \
  --data-root "${ADE20K_ROOT}" \
  --output-dir "${OUT_DIR}" \
  --batch-size "${BS_PER_GPU}" \
  --num-workers 4 \
  --total-iters "${TOTAL_ITERS}"

echo "=== Completed Fox Frozen ADE20K Eval: ${OUT_DIR} ==="
cat "${OUT_DIR}/results-semantic-segmentation.csv" || true
