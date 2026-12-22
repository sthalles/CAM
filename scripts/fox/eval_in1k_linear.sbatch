#!/usr/bin/env bash
# Frozen ImageNet-1K k-NN and Linear probing on Fox (ec35 / accel, 4x RTX 3090).
# Preserves the exact default DINOv3 global batch size of 1,024 (4 GPUs x 256)
# across 10 epochs x 1,250 iterations.
#
# Usage:
#   sbatch scripts/fox/eval_in1k_linear.sbatch <EVAL_NAME> <CONFIG_YAML> <CKPT_PATH>
#SBATCH --job-name=cam_linprobe
#SBATCH --account=ec35
#SBATCH --partition=accel
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=24
#SBATCH --mem=64G
#SBATCH --gres=gpu:rtx_3090:4
#SBATCH --time=14:00:00
#SBATCH --output=runs/slurm_linprobe_%x_%j.log

set -euo pipefail

EVAL_NAME=${1:?Usage: sbatch $0 <EVAL_NAME> <CONFIG_YAML> <CKPT_PATH>}
CONFIG_FILE=${2:?Missing CONFIG_YAML}
CKPT_PATH=${3:?Missing CKPT_PATH}

REPO_DIR="/fp/projects01/ec35/homes/ec-thallesss/representation_learning/src/methods/OT-CAM"
IN1K_QUIX_ROOT="/fp/projects01/ec35/data/quixdata/IN1k"
TRAIN_DATASET="ImageNetQuix:split=TRAIN:root=${IN1K_QUIX_ROOT}"
VAL_DATASET="ImageNetQuix:split=VAL:root=${IN1K_QUIX_ROOT}"

OUT_DIR="${REPO_DIR}/runs/eval_${EVAL_NAME}"
KNN_OUT="${OUT_DIR}/knn"
LIN_OUT="${OUT_DIR}/linear"

export PATH="/fp/homes01/u01/ec-thallesss/.conda/envs/pt2/bin:${PATH}"
export PYTHONPATH="${REPO_DIR}:${PYTHONPATH:-}"
export NCCL_P2P_DISABLE="${NCCL_P2P_DISABLE:-1}"
export NCCL_IB_DISABLE="${NCCL_IB_DISABLE:-1}"
export OMP_NUM_THREADS=1

cd "${REPO_DIR}"
mkdir -p "${KNN_OUT}" "${LIN_OUT}"

pick_free_port() {
  python -c 'import socket; s = socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1]); s.close()'
}

NPROC=${SLURM_GPUS_ON_NODE:-4}
GLOBAL_BS=1024
LIN_BS_PER_GPU=$((GLOBAL_BS / NPROC))

echo "=== Fox Frozen IN-1K Eval: ${EVAL_NAME} | GPUs=${NPROC} | Linear BS=${LIN_BS_PER_GPU}x${NPROC}=${GLOBAL_BS} | Ckpt=${CKPT_PATH} ==="

if [ -f "${KNN_OUT}/results-knn.csv" ]; then
  echo "--- [1/2] Skipping k-NN (already completed: ${KNN_OUT}/results-knn.csv) ---"
else
  PORT_KNN=$(pick_free_port)
  echo "--- [1/2] Running frozen ImageNet-1K k-NN evaluation (port ${PORT_KNN}) ---"
  torchrun --nproc_per_node="${NPROC}" --master_port="${PORT_KNN}" -m cam.eval.knn \
    model.config_file="${CONFIG_FILE}" \
    model.pretrained_weights="${CKPT_PATH}" \
    train.dataset="${TRAIN_DATASET}" \
    train.batch_size=256 \
    train.num_workers=5 \
    train.ks="[10,20]" \
    eval.test_dataset="${VAL_DATASET}" \
    eval.num_workers=5 \
    output_dir="${KNN_OUT}"
fi

PORT_LIN=$(pick_free_port)
echo "--- [2/2] Running frozen ImageNet-1K Linear evaluation (port ${PORT_LIN}) ---"
torchrun --nproc_per_node="${NPROC}" --master_port="${PORT_LIN}" -m cam.eval.linear \
  model.config_file="${CONFIG_FILE}" \
  model.pretrained_weights="${CKPT_PATH}" \
  train.dataset="${TRAIN_DATASET}" \
  train.val_dataset="${VAL_DATASET}" \
  train.batch_size="${LIN_BS_PER_GPU}" \
  train.num_workers=5 \
  train.epochs=10 \
  train.epoch_length=1250 \
  train.resume=false \
  eval.batch_size=256 \
  eval.num_workers=5 \
  output_dir="${LIN_OUT}"

echo "=== Completed Fox Frozen IN-1K Eval: ${OUT_DIR} ==="
cat "${KNN_OUT}/results-knn.csv" || true
cat "${LIN_OUT}/results-linear.csv" || true
