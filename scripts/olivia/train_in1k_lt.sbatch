#!/usr/bin/env bash
# Controlled ImageNet-LT (800 epochs, 90,400 steps, global BS=1,024) pre-training
# and automatic Many/Medium/Few-shot frozen evaluation on Olivia (nn8104k / accel, NVIDIA GH200 120GB).
#
# Minimum-GPU allocation:
#   - 2x GH200 120GB (default): bs=512/GPU + full activation checkpointing (~35-45 GiB/GPU), global BS=1,024.
#   - 4x GH200 120GB (override --gpus-per-node=4 --cpus-per-task=32 --mem=320G): bs=256/GPU (~62 GiB/GPU), global BS=1,024.
#
# Usage:
#   sbatch scripts/olivia/train_in1k_lt.sbatch <RUN_NAME> <CONFIG_YAML> [EXTRA_OPTS...]
#
#SBATCH --job-name=cam_in1k_lt
#SBATCH --account=nn8104k
#SBATCH --partition=accel
#SBATCH --nodes=1
#SBATCH --gpus-per-node=2
#SBATCH --cpus-per-task=16
#SBATCH --mem=200G
#SBATCH --time=2-12:00:00
#SBATCH --output=/cluster/work/projects/nn8104k/silvatha/methods/ot_cam/slurm-%x-%j.out

set -euo pipefail

RUN_NAME=${1:?Usage: sbatch $0 <RUN_NAME> <CONFIG_YAML> [EXTRA_OPTS...]}
CONFIG_FILE=${2:?Missing CONFIG_YAML}
shift 2

HOST_PROJECT_ROOT="/cluster/projects/nn8104k/homes/silvatha/methods/CAM"
CONTAINER_MOUNT_POINT="/cam"
CONTAINER_PATH="/cluster/projects/nn8104k/homes/silvatha/container/pytorch_25.12-py3.sif"
VENV_PATH="/cluster/projects/nn8104k/homes/silvatha/cam_venv"
HOST_DATAPATH="/cluster/projects/nn8104k/data"
OUT_DIR="/cluster/work/projects/nn8104k/silvatha/methods/ot_cam/${RUN_NAME}"
LIBFABRIC_PATH="/opt/cray/libfabric/1.22.0/lib64"
SCONTROL_PATH=$(command -v scontrol)
TORCHRUN_PATH="/usr/local/bin/torchrun"

TRAIN_DATASET="ImageNetLTQuix:split=TRAIN:root=/dataset/IN1k"
VAL_DATASET="ImageNetQuix:split=VAL:root=/dataset/IN1k"
CLASS_GROUPS_SOURCE="/dataset/IN1k/lt_train.json"

NPROC=${SLURM_GPUS_ON_NODE:-2}
GLOBAL_BS=1024
BS_PER_GPU=$((GLOBAL_BS / NPROC))

mkdir -p "${OUT_DIR}"

EXTRA_AC=""
if [ "${BS_PER_GPU}" -gt 256 ]; then
  EXTRA_AC="train.checkpointing=true train.checkpointing_full=true"
fi

EXTRA_ARGS="$*"

echo "=== Olivia ImageNet-LT: ${RUN_NAME} | GPUs=${NPROC}x GH200 | BS=${BS_PER_GPU}x${NPROC}=${GLOBAL_BS} | AC=[${EXTRA_AC}] ==="
echo "    Config=${CONFIG_FILE} | Out=${OUT_DIR} | Node=$(hostname) | JobID=${SLURM_JOB_ID}"

srun apptainer exec --nv \
  --bind "${LIBFABRIC_PATH}:/usr/lib64" \
  --bind "${SCONTROL_PATH}:/usr/bin/scontrol" \
  -B "${HOST_PROJECT_ROOT}:${CONTAINER_MOUNT_POINT}" \
  -B "${VENV_PATH}:${VENV_PATH}" \
  -B "${HOST_DATAPATH}:/dataset" \
  -B /cluster/work/projects/nn8104k \
  --pwd "${CONTAINER_MOUNT_POINT}" \
  "${CONTAINER_PATH}" \
  bash -c "
    set -euo pipefail
    source '${VENV_PATH}/bin/activate'

    CUDA_FIX_DIR='/tmp/cuda_fix_${SLURM_JOB_ID}'
    mkdir -p \"\$CUDA_FIX_DIR\"
    REAL_LIB='/usr/local/cuda/compat/lib.real/libcuda.so.1'
    if [ -f \"\$REAL_LIB\" ]; then
      ln -sf \"\$REAL_LIB\" \"\$CUDA_FIX_DIR/libcuda.so\"
      ln -sf \"\$REAL_LIB\" \"\$CUDA_FIX_DIR/libcuda.so.1\"
      export LD_LIBRARY_PATH=\"\$CUDA_FIX_DIR:/usr/lib64:\${LD_LIBRARY_PATH:-}\"
      export LIBRARY_PATH=\"\$CUDA_FIX_DIR:\${LIBRARY_PATH:-}\"
      export TRITON_LIBCUDA_PATH=\"\$CUDA_FIX_DIR/libcuda.so\"
      export LD_PRELOAD=\"\$REAL_LIB\"
    fi

    export PYTHONPATH='${CONTAINER_MOUNT_POINT}':\"\${PYTHONPATH:-}\"
    export OMP_NUM_THREADS=1

    pick_free_port() {
      python -c 'import socket; s = socket.socket(); s.bind((\"127.0.0.1\", 0)); print(s.getsockname()[1]); s.close()'
    }

    nvidia-smi --query-gpu=index,name,memory.total,memory.free --format=csv

    PORT_TRAIN=\$(pick_free_port)
    echo \"--- Training on port \${PORT_TRAIN} ---\"
    '${TORCHRUN_PATH}' \
      --nproc_per_node='${NPROC}' \
      --master_port=\"\${PORT_TRAIN}\" \
      -m cam.train.train \
      --config-file '${CONFIG_FILE}' \
      --output-dir '${OUT_DIR}' \
      'train.dataset_path=${TRAIN_DATASET}' \
      'train.batch_size_per_gpu=${BS_PER_GPU}' \
      'train.num_workers=6' \
      'train.compile=false' \
      ${EXTRA_AC} \
      ${EXTRA_ARGS}

    FINAL_CKPT=\$(find '${OUT_DIR}/eval' -name 'teacher_checkpoint.pth' -size +1M 2>/dev/null | sort -V | tail -n 1 || true)
    if [ -n \"\${FINAL_CKPT}\" ]; then
      if [ \"\${KEEP_FINAL_CKPT:-0}\" != '1' ] && [ -d '${OUT_DIR}/ckpt' ]; then
        echo '=== Pruning FSDP2 resume shards (${OUT_DIR}/ckpt) after clean completion ==='
        rm -rf '${OUT_DIR}/ckpt'
      fi

      EVAL_OUT='${OUT_DIR}/eval_lt_splits'
      KNN_OUT=\"\${EVAL_OUT}/knn\"
      LIN_OUT=\"\${EVAL_OUT}/linear\"
      mkdir -p \"\${KNN_OUT}\" \"\${LIN_OUT}\"

      PORT_KNN=\$(pick_free_port)
      echo \"=== [Post-Train 1/2] Frozen Many/Medium/Few-shot k-NN (port \${PORT_KNN}) ===\"
      '${TORCHRUN_PATH}' --nproc_per_node='${NPROC}' --master_port=\"\${PORT_KNN}\" -m cam.eval.knn \
        'model.config_file=${OUT_DIR}/config.yaml' \
        \"model.pretrained_weights=\${FINAL_CKPT}\" \
        'train.dataset=${TRAIN_DATASET}' \
        'train.batch_size=256' \
        'train.num_workers=6' \
        'train.ks=[10,20]' \
        'eval.test_dataset=${VAL_DATASET}' \
        'eval.num_workers=6' \
        'eval.class_groups_source=${CLASS_GROUPS_SOURCE}' \
        \"output_dir=\${KNN_OUT}\"

      PORT_LIN=\$(pick_free_port)
      echo \"=== [Post-Train 2/2] Frozen Many/Medium/Few-shot Linear (port \${PORT_LIN}) ===\"
      '${TORCHRUN_PATH}' --nproc_per_node='${NPROC}' --master_port=\"\${PORT_LIN}\" -m cam.eval.linear \
        'model.config_file=${OUT_DIR}/config.yaml' \
        \"model.pretrained_weights=\${FINAL_CKPT}\" \
        'train.dataset=${TRAIN_DATASET}' \
        'train.val_dataset=${VAL_DATASET}' \
        'train.batch_size=${BS_PER_GPU}' \
        'train.num_workers=6' \
        'train.epochs=10' \
        'train.epoch_length=1250' \
        'train.resume=true' \
        'eval.batch_size=256' \
        'eval.num_workers=6' \
        'eval.class_groups_source=${CLASS_GROUPS_SOURCE}' \
        \"output_dir=\${LIN_OUT}\"

      echo '=== Completed Olivia ImageNet-LT Train + Split Eval ==='
      cat \"\${KNN_OUT}/results-knn.csv\" || true
      cat \"\${LIN_OUT}/results-linear.csv\" || true
    fi
  "
