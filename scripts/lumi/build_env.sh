#!/bin/bash -l
# Build the CAM Python venv (quixdata + CAM deps) on top of LUMI's LAIF PyTorch container
# and pack it into a single-inode SquashFS overlay at /project/project_465003462/thalles/cam-env.sqsh.
set -euo pipefail

module purge >/dev/null 2>&1 || true
module load Local-LAIF lumi-aif-singularity-bindings/1.0.1

SIF=/appl/local/laifs/containers/lumi-multitorch-u24r72f21m50t211-20261028_090706/lumi-multitorch-torch-u24r72f21m50t211-20261028_090706.sif
PROJECT_ROOT=/project/project_465003462/thalles
SCRATCH_ROOT=/scratch/project_465003462/thalles/CAM
BUILD_DIR="$SCRATCH_ROOT/tmp_env_build"
QUIX_SRC="$SCRATCH_ROOT/cache/quixdata"

mkdir -p "$PROJECT_ROOT" "$SCRATCH_ROOT/cache/pip" "$BUILD_DIR"
export PIP_CACHE_DIR="$SCRATCH_ROOT/cache/pip"

rm -rf "$QUIX_SRC" "$BUILD_DIR/cam-env"
git clone --depth 1 --quiet https://github.com/mariuaas/quixdata.git "$QUIX_SRC"

singularity exec -B /project/project_465003462,/scratch/project_465003462 "$SIF" bash -c "
set -euo pipefail
python -m venv --system-site-packages '$BUILD_DIR/cam-env'
source '$BUILD_DIR/cam-env/bin/activate'
pip install --quiet --no-build-isolation --no-deps '$QUIX_SRC'
pip install --quiet omegaconf ftfy regex scikit-learn submitit termcolor torchmetrics psutil pytest scipy pandas ruff mypy
python -c 'import torch, torchvision, omegaconf, quixdata; print(\"OK:\", torch.__version__, torchvision.__version__, quixdata.QuixDataset)'
"

rm -f "$PROJECT_ROOT/cam-env.sqsh"
mksquashfs "$BUILD_DIR/cam-env" "$PROJECT_ROOT/cam-env.sqsh" -processors 4 -no-xattrs -quiet
rm -rf "$BUILD_DIR/cam-env"
ls -lh "$PROJECT_ROOT/cam-env.sqsh"
