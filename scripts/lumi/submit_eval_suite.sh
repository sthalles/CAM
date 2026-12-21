#!/usr/bin/env bash
# Submit all staged frozen evaluation benchmarks on LUMI small-g for a given checkpoint.
# Usage:
#   bash scripts/lumi/submit_eval_suite.sh <EVAL_NAME> <CONFIG_YAML> <CKPT_PATH> [DATA_ROOT]
set -euo pipefail

EVAL_NAME=${1:?usage: bash submit_eval_suite.sh EVAL_NAME CONFIG_YAML CKPT_PATH [DATA_ROOT]}
CONFIG_FILE=${2:?missing CONFIG_YAML}
CKPT_PATH=${3:?missing CKPT_PATH}
DATA_ROOT=${4:-/scratch/project_465003462/thalles/data}

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)

echo "=== Dispatching LUMI Frozen Eval Suite: $EVAL_NAME ==="
echo "    Config : $CONFIG_FILE"
echo "    Ckpt   : $CKPT_PATH"
echo "    Data   : $DATA_ROOT"

# 1. ImageNet-1K k-NN + Linear (always staged at /scratch/project_465003462/data/IN1k)
sbatch "$SCRIPT_DIR/eval_in1k.sbatch" "$EVAL_NAME" "$CONFIG_FILE" "$CKPT_PATH"

# 2. NYU Depth v2 linear probing
if [ -f "$DATA_ROOT/NYU/nyu_train.txt" ]; then
  sbatch "$SCRIPT_DIR/eval_depth_nyu.sbatch" "$EVAL_NAME" "$CONFIG_FILE" "$CKPT_PATH" "$DATA_ROOT/NYU"
else
  echo "[SKIP] NYU Depth not staged at $DATA_ROOT/NYU (missing nyu_train.txt)"
fi

# 3. ADE20K linear semantic segmentation
if [ -d "$DATA_ROOT/ADEChallengeData2016/images/training" ]; then
  sbatch "$SCRIPT_DIR/eval_ade20k.sbatch" "$EVAL_NAME" "$CONFIG_FILE" "$CKPT_PATH" "$DATA_ROOT/ADEChallengeData2016"
else
  echo "[SKIP] ADE20K not staged at $DATA_ROOT/ADEChallengeData2016"
fi

# 4. DAVIS 2017 video object segmentation
if [ -f "$DATA_ROOT/DAVIS/ImageSets/2017/val.txt" ]; then
  sbatch "$SCRIPT_DIR/eval_davis.sbatch" "$EVAL_NAME" "$CONFIG_FILE" "$CKPT_PATH" "$DATA_ROOT/DAVIS"
else
  echo "[SKIP] DAVIS 2017 not staged at $DATA_ROOT/DAVIS"
fi

# 5. ROx/RPar retrieval + INRIA Copydays Strong
if [ -d "$DATA_ROOT/retrieval" ] || [ -d "$DATA_ROOT/copydays" ]; then
  sbatch "$SCRIPT_DIR/eval_retrieval_copydays.sbatch" "$EVAL_NAME" "$CONFIG_FILE" "$CKPT_PATH" \
    "$DATA_ROOT/retrieval" "$DATA_ROOT/copydays"
else
  echo "[SKIP] Retrieval/Copydays not staged under $DATA_ROOT/{retrieval,copydays}"
fi

# 6. 8-dataset Transfer Learning
if [ -d "$DATA_ROOT/transfer" ]; then
  sbatch "$SCRIPT_DIR/eval_transfer.sbatch" "$EVAL_NAME" "$CONFIG_FILE" "$CKPT_PATH" "$DATA_ROOT/transfer"
else
  echo "[SKIP] Transfer datasets not staged at $DATA_ROOT/transfer"
fi
