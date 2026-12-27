#!/usr/bin/env bash
# Fast 1-GPU frozen evaluation suite on Fox (ec35 / accel):
#   1. DAVIS 2017 semi-supervised video object segmentation ((J&F)_m, J_m, F_m)
#   2. ROxford5k / RParis6k retrieval + INRIA Copydays Strong copy detection (mAP)
#   3. 8-dataset frozen Transfer Learning (CUB, Aircraft, Caltech, Pets, DTD, Food, Flowers, Cars)
#
# Usage:
#   sbatch scripts/fox/eval_fast_suite.sbatch <EVAL_NAME> <CONFIG_YAML> <CKPT_PATH>
#SBATCH --job-name=cam_fast_eval
#SBATCH --account=ec35
#SBATCH --partition=accel
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --gres=gpu:1
#SBATCH --time=04:00:00
#SBATCH --output=runs/slurm_fast_eval_%x_%j.log

set -euo pipefail

EVAL_NAME=${1:?Usage: sbatch $0 <EVAL_NAME> <CONFIG_YAML> <CKPT_PATH>}
CONFIG_FILE=${2:?Missing CONFIG_YAML}
CKPT_PATH=${3:?Missing CKPT_PATH}

REPO_DIR="/fp/projects01/ec35/homes/ec-thallesss/representation_learning/src/methods/OT-CAM"
DATA_ROOT="/fp/projects01/ec35/data"
DAVIS_ROOT="${DATA_ROOT}/davis2017/DAVIS"
RETRIEVAL_ROOT="${DATA_ROOT}/revisitop/data/datasets"
COPYDAYS_ROOT="${DATA_ROOT}/copydays"

OUT_BASE="${REPO_DIR}/runs/eval_${EVAL_NAME}"
DAVIS_OUT="${OUT_BASE}/davis2017"
RET_OUT="${OUT_BASE}/retrieval"
XFER_OUT="${OUT_BASE}/transfer"

export PATH="/fp/homes01/u01/ec-thallesss/.conda/envs/pt2/bin:${PATH}"
export PYTHONPATH="${REPO_DIR}:${PYTHONPATH:-}"
export NCCL_P2P_DISABLE="${NCCL_P2P_DISABLE:-1}"
export NCCL_IB_DISABLE="${NCCL_IB_DISABLE:-1}"
export OMP_NUM_THREADS=4

cd "${REPO_DIR}"
mkdir -p "${DAVIS_OUT}" "${RET_OUT}" "${XFER_OUT}"

pick_free_port() {
  python -c 'import socket; s = socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1]); s.close()'
}

echo "=== Fox Fast Eval Suite: ${EVAL_NAME} | Node=$(hostname) | Ckpt=${CKPT_PATH} ==="
nvidia-smi --query-gpu=index,name,memory.total --format=csv

# 1. DAVIS 2017
if [ -f "${DAVIS_OUT}/results-davis2017.csv" ]; then
  echo "--- [1/3] Skipping DAVIS 2017 (already done) ---"
else
  PORT=$(pick_free_port)
  echo "--- [1/3] Running DAVIS 2017 (port ${PORT}) ---"
  torchrun --nproc_per_node=1 --master_port="${PORT}" -m cam.eval.davis \
    --config-file "${CONFIG_FILE}" \
    --pretrained-weights "${CKPT_PATH}" \
    --data-root "${DAVIS_ROOT}" \
    --output-dir "${DAVIS_OUT}"
fi

# 2. ROxford5k / RParis6k + Copydays Strong
if [ -f "${RET_OUT}/results-retrieval.csv" ]; then
  echo "--- [2/3] Skipping Retrieval + Copydays (already done) ---"
else
  PORT=$(pick_free_port)
  echo "--- [2/3] Running ROxford5k / RParis6k + Copydays Strong (port ${PORT}) ---"
  torchrun --nproc_per_node=1 --master_port="${PORT}" -m cam.eval.retrieval \
    --config-file "${CONFIG_FILE}" \
    --pretrained-weights "${CKPT_PATH}" \
    --retrieval-root "${RETRIEVAL_ROOT}" \
    --copydays-root "${COPYDAYS_ROOT}" \
    --output-dir "${RET_OUT}"
fi

# 3. 8-Dataset Transfer Learning
if [ -f "${XFER_OUT}/results-transfer.csv" ]; then
  echo "--- [3/3] Skipping 8-Dataset Transfer (already done) ---"
else
  PORT=$(pick_free_port)
  echo "--- [3/3] Running 8-Dataset Transfer Learning (port ${PORT}) ---"
  torchrun --nproc_per_node=1 --master_port="${PORT}" -m cam.eval.transfer \
    --config-file "${CONFIG_FILE}" \
    --pretrained-weights "${CKPT_PATH}" \
    --data-root "${DATA_ROOT}" \
    --output-dir "${XFER_OUT}" \
    --num-workers 4
fi

echo "=== Completed Fox Fast Eval Suite: ${OUT_BASE} ==="
echo "--- DAVIS 2017 ---"; cat "${DAVIS_OUT}/results-davis2017.csv" || true
echo "--- Retrieval + Copydays ---"; cat "${RET_OUT}/results-retrieval.csv" || true
echo "--- Transfer ---"; cat "${XFER_OUT}/results-transfer.csv" || true
