#!/usr/bin/env bash
# Controlled ImageNet-LT (400 epochs, 45,200 steps, global BS=1,024) pre-training
# and automatic Many/Medium/Few-shot frozen evaluation on Fox (ec35 / accel).
#
# Usage:
#   sbatch scripts/fox/train_in1k_lt.sbatch <RUN_NAME> <CONFIG_YAML> [EXTRA_OPTS...]
#   sbatch --gres=gpu:a100_80:4 scripts/fox/train_in1k_lt.sbatch <RUN_NAME> <CONFIG_YAML> [EXTRA_OPTS...]
#
#SBATCH --job-name=cam_in1k_lt
#SBATCH --account=ec35
#SBATCH --partition=accel
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=48
#SBATCH --mem=256G
#SBATCH --gres=gpu:h200_nvl:4
#SBATCH --time=1-00:00:00
#SBATCH --output=runs/slurm_lt_%x_%j.log

set -euo pipefail

RUN_NAME=${1:?Usage: sbatch $0 <RUN_NAME> <CONFIG_YAML> [EXTRA_OPTS...]}
CONFIG_FILE=${2:?Missing CONFIG_YAML}
shift 2

REPO_DIR="/fp/projects01/ec35/homes/ec-thallesss/representation_learning/src/methods/OT-CAM"
IN1K_LT_ROOT="${REPO_DIR}/data/in1k_lt"
TRAIN_DATASET="ImageNetLTQuix:split=TRAIN:root=${IN1K_LT_ROOT}"
VAL_DATASET="ImageNetQuix:split=VAL:root=${IN1K_LT_ROOT}"
CLASS_GROUPS_SOURCE="${IN1K_LT_ROOT}/lt_train.json"
OUT_DIR="${REPO_DIR}/runs/${RUN_NAME}"

export PATH="/fp/homes01/u01/ec-thallesss/.conda/envs/pt2/bin:${PATH}"
export PYTHONPATH="${REPO_DIR}:${PYTHONPATH:-}"
export NCCL_IB_DISABLE="${NCCL_IB_DISABLE:-1}"
export OMP_NUM_THREADS=1

GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -n 1 || true)
GPU_MEM_MB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -n 1 || echo "80000")
if [[ "${GPU_NAME}" != *"H200"* && "${GPU_NAME}" != *"H100"* ]]; then
  export NCCL_P2P_DISABLE="${NCCL_P2P_DISABLE:-1}"
fi

cd "${REPO_DIR}"
mkdir -p "${OUT_DIR}"

pick_free_port() {
  python -c 'import socket; s = socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1]); s.close()'
}

NPROC=${SLURM_GPUS_ON_NODE:-4}
GLOBAL_BS=1024
BS_PER_GPU=$((GLOBAL_BS / NPROC))

EXTRA_AC=()
if [ "${GPU_MEM_MB}" -lt 70000 ]; then
  EXTRA_AC=("train.checkpointing=true")
fi

PORT_TRAIN=$(pick_free_port)
echo "=== Fox ImageNet-LT Training: ${RUN_NAME} | GPU=${GPU_NAME} (${GPU_MEM_MB} MB) x ${NPROC} | BS=${BS_PER_GPU}x${NPROC}=${GLOBAL_BS} ==="
echo "    Config=${CONFIG_FILE} | Out=${OUT_DIR} | Port=${PORT_TRAIN}"

torchrun --nproc_per_node="${NPROC}" --master_port="${PORT_TRAIN}" -m cam.train.train \
  --config-file "${CONFIG_FILE}" \
  --output-dir "${OUT_DIR}" \
  "train.dataset_path=${TRAIN_DATASET}" \
  "train.batch_size_per_gpu=${BS_PER_GPU}" \
  "train.num_workers=10" \
  "train.compile=false" \
  ${EXTRA_AC[@]+"${EXTRA_AC[@]}"} \
  "$@"

# Locate final teacher checkpoint (iter 45199 for 400ep x 113 iters)
FINAL_CKPT=$(find "${OUT_DIR}/eval" -name 'teacher_checkpoint.pth' -size +1M 2>/dev/null | sort -V | tail -n 1 || true)
if [ -n "${FINAL_CKPT}" ]; then
  if [ "${KEEP_FINAL_CKPT:-0}" != "1" ] && [ -d "${OUT_DIR}/ckpt" ]; then
    echo "=== Pruning FSDP2 resume shards (${OUT_DIR}/ckpt) after clean completion ==="
    rm -rf "${OUT_DIR}/ckpt"
  fi

  EVAL_OUT="${OUT_DIR}/eval_lt_splits"
  KNN_OUT="${EVAL_OUT}/knn"
  LIN_OUT="${EVAL_OUT}/linear"
  mkdir -p "${KNN_OUT}" "${LIN_OUT}"

  PORT_KNN=$(pick_free_port)
  echo "=== [Post-Train 1/2] Frozen Many/Medium/Few-shot k-NN (${FINAL_CKPT}, port ${PORT_KNN}) ==="
  torchrun --nproc_per_node="${NPROC}" --master_port="${PORT_KNN}" -m cam.eval.knn \
    "model.config_file=${OUT_DIR}/config.yaml" \
    "model.pretrained_weights=${FINAL_CKPT}" \
    "train.dataset=${TRAIN_DATASET}" \
    "train.batch_size=256" \
    "train.num_workers=8" \
    "train.ks=[10,20]" \
    "eval.test_dataset=${VAL_DATASET}" \
    "eval.num_workers=8" \
    "eval.class_groups_source=${CLASS_GROUPS_SOURCE}" \
    "output_dir=${KNN_OUT}"

  PORT_LIN=$(pick_free_port)
  echo "=== [Post-Train 2/2] Frozen Many/Medium/Few-shot Linear (${FINAL_CKPT}, port ${PORT_LIN}) ==="
  torchrun --nproc_per_node="${NPROC}" --master_port="${PORT_LIN}" -m cam.eval.linear \
    "model.config_file=${OUT_DIR}/config.yaml" \
    "model.pretrained_weights=${FINAL_CKPT}" \
    "train.dataset=${TRAIN_DATASET}" \
    "train.val_dataset=${VAL_DATASET}" \
    "train.batch_size=${BS_PER_GPU}" \
    "train.num_workers=8" \
    "train.epochs=10" \
    "train.epoch_length=1250" \
    "train.resume=false" \
    "eval.batch_size=256" \
    "eval.num_workers=8" \
    "eval.class_groups_source=${CLASS_GROUPS_SOURCE}" \
    "output_dir=${LIN_OUT}"

  echo "=== Completed ImageNet-LT Train + Split Eval: ${OUT_DIR} ==="
  cat "${KNN_OUT}/results-knn.csv" || true
  cat "${LIN_OUT}/results-linear.csv" || true
fi
