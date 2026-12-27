# Running CAM on Olivia (Sigma2) and Fox (Educloud)

Operational reference for **Olivia** (`nn8104k`, NVIDIA GH200 120GB) and **Fox** (`ec35`, RTX 3090 / A100 / H200). For LUMI, see [LUMI.md](LUMI.md).

---

## 1. SSH ControlMaster Setup

Open persistent sockets (4h) so non-interactive sync and monitoring scripts run without re-prompting:

```bash
# Olivia (Sigma2)
ssh -MNf -o ControlMaster=yes -o ControlPath=~/.ssh/olivia-ctrl -o ControlPersist=4h -o ServerAliveInterval=30 thalva@olivia.sigma2.no

# Fox (Educloud)
ssh -MNf -o ControlMaster=yes -o ControlPath=~/.ssh/fox-ctrl -o ControlPersist=4h -o ServerAliveInterval=30 ec-thallesss@fox.educloud.no
```

Check all open clusters at once with `bash scripts/check_clusters.sh`, and push + syntax-check + sync all open clusters via `bash scripts/push_and_sync.sh`.

---

## 2. Olivia (`thalva@olivia.sigma2.no`, Account `nn8104k`)

### Architecture & Storage Layout
- **Hardware**: `accel` partition (`7-00:00:00` max walltime) — 112 nodes × **4 NVIDIA GH200 120GB** superchips (`aarch64` Grace Hopper, 288 ARM64 cores, 808 GiB RAM). Login nodes (`uan*`) are `x86_64`, so ARM64 containers run only on `accel` nodes.
- **Billing**: `accel` bills **GPUs + requested GiB RAM** (`0.1294 units/GiB`). Check quota and live queue with `cost -p nn8104k` and `qsumm --gpu`.

| Purpose | Olivia Path | Persistence / Notes |
|---|---|---|
| **Git-tracked source code** | `/cluster/projects/nn8104k/homes/silvatha/methods/CAM` | Persistent (`CAM_archive/` holds legacy repo). |
| **Container image** | `/cluster/projects/nn8104k/homes/silvatha/container/pytorch_25.12-py3.sif` | Persistent (8.5 GB; PyTorch `2.10+nv25.12`, CUDA 13.1, Python 3.12, `sklearn`, `scipy`, `pandas`, `pytest`). |
| **Extra Python packages** | `~/.local/lib/python3.12/site-packages/` | Persistent (`quixdata`, `omegaconf`, `torchmetrics`, `submitit`, `termcolor`, `ftfy`). **Never store venvs on `/cluster/work`** (auto-purged when old). |
| **Run outputs & checkpoints** | `/cluster/work/projects/nn8104k/silvatha/methods/ot_cam/<RUN_NAME>` | Fast scratch; auto-prunes `ckpt/` after clean completion; copy important checkpoints locally (`experiments/`). |
| **ImageNet-1K & LT (`quixdata`)** | `/cluster/projects/nn8104k/data/IN1k` | Read-only; contains `train_0000..0016.tar`, `val_0000.tar`, `lt_train.json`, `lt_val.json`, `synset_match.json`. |

### Verified Gold-Standard GH200 Recipe (`scripts/olivia/train_in1k_lt.sbatch`)
- **Minimum-GPU allocation**: **`2× GH200 120GB`** (`bs=512/GPU`, global BS `1,024`) with selective AC (`train.checkpointing=true train.checkpointing_full=false`), `train.compile=true`, `36` Grace CPUs (`14` workers/GPU, `prefetch_factor=1` via `cam/data/loaders.py`), and `240G` RAM.
- **Measured throughput & VRAM (ViT-B/16 ImageNet-LT, 400 ep = 45,200 steps — optimal over 800 ep which overfits by `-1.6%` to `-2.6%`)**:
  - **OT-CAM v3 / `MaSSL++`**: `1.55–1.65 s/iter` (`data = 0.06–0.15s`), **`21.4 GiB / 120 GiB` VRAM**, ~`22.9h` (~`46 GPU-h`).
  - **Parametric DINOv3**: `1.52–1.75 s/iter`, **`49.8 GiB / 120 GiB` VRAM** (`2.3×` higher VRAM due to 67M `last_layer` weights + optimizer states), ~`24.2h` (~`48 GPU-h`).
- **Port & Triton hygiene**: Always pick an ephemeral port (`pick_free_port`) on shared mixed nodes, isolate `CUDA_FIX_DIR="/tmp/cuda_fix_${SLURM_JOB_ID}"`, and preload `/usr/local/cuda/compat/lib.real/libcuda.so.1` for Triton `torch.compile`.

---

## 3. Fox (`ec-thallesss@fox.educloud.no`, Account `ec35`)

### Layout & Environment
- **Repo**: `/fp/projects01/ec35/homes/ec-thallesss/representation_learning/src/methods/OT-CAM`
- **Conda env**: `/fp/homes01/u01/ec-thallesss/.conda/envs/pt2` (`torch 2.6.0+cu124`, `torchvision`, `omegaconf`, `quixdata`, `torchmetrics`, `sklearn`, `submitit`, `termcolor`; run the full suite via `python cam/tests/run_all.py`).
- **Networking**: Set `NCCL_IB_DISABLE=1` always on single-node jobs, and `NCCL_P2P_DISABLE=1` on non-H100/H200 GPUs (RTX 3090, A100, A40, L40S). Always use `pick_free_port` to prevent `EADDRINUSE` on shared nodes.
- **Shared-node I/O rule**: Do **not** run two heavy ImageNet tar-reading evaluations concurrently on the same `rtx_3090` node (e.g., `gpu-11`) — 40 competing DataLoader workers double iter time (`2.45s → 5.08s`); chain them with `--dependency=afterany:<JOBID>`.

### Pre-Staged Downstream Evaluation Datasets (`/fp/projects01/ec35/data/`)
All downstream datasets for Ticket 03/05/08 evaluations are already staged read-only on Fox:
- **ImageNet-1K (`quixdata`)**: `/fp/projects01/ec35/data/quixdata/IN1k` (and symlinked + LT JSONs at `OT-CAM/data/in1k_lt`)
- **NYU Depth v2**: `/fp/projects01/ec35/data/NYU`
- **ADE20K**: `/fp/projects01/ec35/data/ADEChallengeData2016`
- **DAVIS 2017**: `/fp/projects01/ec35/data/davis2017/DAVIS`
- **Retrieval (ROx / RPar / Copydays)**: `/fp/projects01/ec35/data/revisitop/data/datasets`, `/fp/projects01/ec35/data/copydays`
- **8-Dataset Transfer**: `CUB_200_2011`, `fgvc-aircraft-2013b`, `caltech101`, `oxford-iiit-pet`, `dtd`, `food-101`, `flowers-102`, `stanford_cars` (plus `sun`) under `/fp/projects01/ec35/data/`
- **Launchers**:
  - `scripts/fox/eval_fast_suite.sbatch` (1 GPU, `4h`: DAVIS 2017 + ROx/RPar/Copydays + 8-Dataset Transfer)
  - `scripts/fox/eval_ade20k.sbatch` (1 GPU, `6h`, `bs=16`: ADE20K 40k-iter linear seg)
  - `scripts/fox/eval_depth_nyu.sbatch` (1 GPU, `6h`, `bs=16`: NYU Depth 38.4k-iter linear depth)
  - `scripts/fox/eval_in1k_linear.sbatch` (4× RTX 3090, `bs=256×4=1,024`, `train.resume=true`, `20h`: IN-1K k-NN + Linear)
  - `scripts/fox/train_in1k_lt.sbatch` (opportunistic LT pre-training)
