# Running CAM on LUMI

Operational guide for developing, testing, and running **Complexity-Adaptive Memory (OT-CAM)** on LUMI-G (`project_465003462`, AMD MI250X GPUs — 8 GCDs per node).

---

## 1. Directory Layout & Storage Policy

| Purpose | LUMI Path | Notes |
|---|---|---|
| **Git-tracked source code** | `/project/project_465003462/thalles/CAM` | Strictly updated via `git` (never ad-hoc file copies). |
| **Python overlay image** | `/project/project_465003462/thalles/cam-env.sqsh` | 72 MB, **1 inode** on `/project`. |
| **Checkpoints, logs, `.npy` dumps** | `/scratch/project_465003462/thalles/CAM/<run_name>` | Never write checkpoints or logs to `/project` or `$HOME`. |
| **Datasets (`quixdata`)** | `/scratch/project_465003462/data/IN1k` | Sharded `.tar` ImageNet-1K (`train.idx.json`) & ImageNet-LT (`lt_train.json`, `lt_val.json`). |

---

## 2. How `cam-env.sqsh` Works

LUMI's `/project` filesystem has a strict 100K file-count (inode) quota, and Lustre metadata slows down when 16–32 GPU ranks import thousands of small Python files simultaneously.

Instead of a bare conda/venv directory on Lustre, we layer a compressed read-only **SquashFS overlay** on top of LUMI's pre-installed LAIF PyTorch ROCm container:

1. **Base container (`$SIF`)**:
   ```
   /appl/local/laifs/containers/lumi-multitorch-u24r72f21m50t211-20261028_090706/lumi-multitorch-torch-u24r72f21m50t211-20261028_090706.sif
   ```
   Provides native `/opt/venv/bin/python` with **PyTorch 2.11 + ROCm 7.2 + torchvision 0.26** and LUMI Slingshot/RCCL bindings via `module load Local-LAIF lumi-aif-singularity-bindings/1.0.1`.
2. **Overlay (`cam-env.sqsh`)**:
   Built once via [build_env.sh](../scripts/lumi/build_env.sh), which creates a temporary venv on `/scratch`, installs `quixdata` (`https://github.com/mariuaas/quixdata`) and CAM's extra Python dependencies (`omegaconf`, `ftfy`, `regex`, `scikit-learn`, `submitit`, `termcolor`, `torchmetrics`, `psutil`, `pytest`, `scipy`), packs it with `mksquashfs` into a single 72 MB file at `/project/project_465003462/thalles/cam-env.sqsh`, and removes the temporary build directory.
3. **Runtime mounting**:
   Every job mounts the overlay into the container and appends its `site-packages` to `PYTHONPATH` **without** replacing the container's `/opt/venv/bin/python`:
   ```bash
   export SINGULARITYENV_PYTHONPATH="$CODE:/user-software/lib/python3.12/site-packages"
   singularity exec \
     -B "/project/project_465003462/thalles/cam-env.sqsh:/user-software:image-src=/" \
     -B /project/project_465003462,/scratch/project_465003462 \
     "$SIF" ...
   ```
   To rebuild after adding dependencies: `bash /project/project_465003462/thalles/CAM/scripts/lumi/build_env.sh`.

---

## 3. Git-Only Remote Workflow

1. Edit and commit locally (e.g., on branch `feat/ot-cam`).
2. Push to LUMI (or GitHub + `git pull` on LUMI):
   ```bash
   GIT_SSH_COMMAND="ssh -S ~/.ssh/lumi-ctrl -o BatchMode=yes" \
     git push ssh://silvatha@lumi.csc.fi/project/project_465003462/thalles/CAM feat/ot-cam:refs/heads/feat/ot-cam
   ```
3. Run unit tests or submit SLURM GPU jobs on LUMI—never run training on login nodes (`uan*`).

---

## 4. LUMI GPU Partitions & 16 / 32 GPU Allocations

Each LUMI-G node has **8 MI250X GCDs** (`--gpus-per-node=8`), 56 usable CPU cores (`--cpus-per-task=56`), and 480 GB usable RAM (`--mem=480G`).

| Partition | Total Nodes | Max Nodes / Job | Max Walltime | Use For |
|---|---|---|---|---|
| **`dev-g`** | 51 | 32 (256 GPUs) | `03:00:00` | Debugging, smoke tests (8 / 16 / 32 GPUs) |
| **`small-g`** | 199 | 4 (32 GPUs) | `3-00:00:00` | 16-GPU (2-node) & 32-GPU (4-node) experiments needing >48h |
| **`standard-g`** | 2,728 | 1024 | `2-00:00:00` | Primary partition for 16-GPU (2-node) & 32-GPU (4-node) full-node training |

### Multi-Node Networking & Caches (Required on LUMI)
- `SINGULARITYENV_NCCL_SOCKET_IFNAME=hsn0,hsn1,hsn2,hsn3` — routes RCCL over LUMI's Cray Slingshot HSN.
- `SINGULARITYENV_MIOPEN_USER_DB_PATH=/tmp/miopen-$USER-$SLURM_JOB_ID` and `SINGULARITYENV_MIOPEN_CUSTOM_CACHE_DIR=/tmp/miopen-$USER-$SLURM_JOB_ID` — keeps MIOpen SQLite caches on node-local `/tmp` (avoids Lustre locking hangs).
- `SINGULARITYENV_OMP_NUM_THREADS=1` — prevents OpenMP oversubscription across 8 ranks per node.

---

## 5. Launch Recipes

### Debugging Smoke Tests (`dev-g`)
```bash
# 16 GPUs (2 nodes x 8 GCDs)
sbatch --nodes=2 scripts/lumi/smoke_test.sbatch smoke_16gpu

# 32 GPUs (4 nodes x 8 GCDs)
sbatch --nodes=4 scripts/lumi/smoke_test.sbatch smoke_32gpu
```

### Production Experiments (`standard-g` / `small-g`)
```bash
# 32 GPUs (4 nodes, global BS = 32 * 32 = 1024) on standard-g
sbatch --partition=standard-g --nodes=4 --time=24:00:00 \
  scripts/lumi/train_cam.sbatch ot_cam_vitb_100ep cam/configs/train/ot_cam_vitb_100ep_lumi.yaml

# 16 GPUs (2 nodes, global BS = 64 * 16 = 1024) on small-g
sbatch --partition=small-g --nodes=2 --time=48:00:00 \
  scripts/lumi/train_cam.sbatch ot_cam_vitb_100ep_16g cam/configs/train/ot_cam_vitb_100ep_lumi.yaml \
  train.batch_size_per_gpu=64

# ImageNet-LT (using lt_train.json already in /scratch/project_465003462/data/IN1k)
sbatch --partition=standard-g --nodes=2 --time=12:00:00 \
  scripts/lumi/train_cam.sbatch ot_cam_in1k_lt cam/configs/train/ot_cam_vitb_100ep_lumi.yaml \
  train.dataset_path=ImageNetLTQuix:split=TRAIN:root=/scratch/project_465003462/data/IN1k \
  train.batch_size_per_gpu=64
```
