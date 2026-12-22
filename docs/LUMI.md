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
   Built once via [build_env.sh](../scripts/lumi/build_env.sh), which creates a temporary venv on `/scratch`, installs `quixdata` (`https://github.com/mariuaas/quixdata`) and CAM's extra Python dependencies (`omegaconf`, `ftfy`, `regex`, `scikit-learn`, `submitit`, `termcolor`, `torchmetrics`, `psutil`, `pytest`, `scipy`, `pandas`, `ruff`, `mypy`), packs it with `mksquashfs` into a single file at `/project/project_465003462/thalles/cam-env.sqsh`, and removes the temporary build directory. Rebuild only when no active SLURM jobs have `cam-env.sqsh` mounted.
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

## 3. GitHub-Synced Remote Workflow

Local dev, GitHub (`origin`), and LUMI stay strictly in sync through GitHub via `scripts/lumi/sync_and_test.sh`:

1. Edit and commit locally on branch `feat/ot-cam`.
2. Push to GitHub (`origin`), fast-forward LUMI from `origin`, and run unit tests inside LUMI's container in one command:
   ```bash
   bash scripts/lumi/sync_and_test.sh
   ```
   (`sync_and_test.sh` reads `GITHUB_TOKEN` via an ephemeral in-memory git credential helper without printing or persisting it.)
3. Submit SLURM GPU jobs only after unit tests pass—never run training on login nodes (`uan*`).

### Multi-Node Hang Bisection Checklist
If a multi-node job stalls mid-training, bisect in **2 steps** before tuning individual env vars:
1. **Split Slingshot/`aws-ofi-nccl` vs. PyTorch/FSDP2**: run a short job with `--export=ALL,SINGULARITYENV_NCCL_NET_PLUGIN=none,SINGULARITYENV_NCCL_NET=Socket`. If it still hangs over pure sockets, the deadlock is in PyTorch/FSDP2, not Slingshot.
2. **Inspect collective order and CUDA streams**: run with `--export=ALL,SINGULARITYENV_NCCL_DEBUG=INFO,SINGULARITYENV_NCCL_DEBUG_SUBSYS=COLL` and verify every rank issues identical `(op, count)` sequences without multiple unsynchronized CUDA streams sharing one RCCL communicator.

### Operational Gotchas
- Always wrap non-interactive remote SSH checks with `timeout 15` so a dropped socket never hangs a session. Use `bash scripts/lumi/check_jobs.sh` to inspect running jobs, recent `sacct` exits, and latest training steps in one SSH call.
- Avoid recursive `find` or `grep -r` across shared Lustre `/project` or `/scratch` directories (use targeted `ls`).
- Strictly read-only outside `/project/project_465003462/thalles/` and `/scratch/project_465003462/thalles/`.
- **`IN1k` `quixdata` layout**: `train.idx.json` is shuffled across classes (never synset-sorted) and each shard value holds ~75K entries — inspect via `len()`/top-level keys only (never dump values to stdout). `lt_train.json` (115,846) and `lt_val.json` (20,000) are JSON lists of sample keys living inside `train_*.tar`, mapped to class IDs `0..999` via `synset_match.json`.
- **Smoke evals vs. full evals**: When `small-g` queues in `(Priority)`, run short (<25 min) eval smoke tests on `dev-g` (`--partition=dev-g`); use `small-g` for full multi-hour evaluations.
- **Transient node CXI aborts & auto-resume**: Multi-node `standard-g` jobs running 8h+ can hit a transient single-node CXI `SIGABRT`. Resubmitting `train_cam.sbatch` with the same `RUN_NAME` auto-resumes cleanly from the latest `ckpt/<iter>`.
- **Storage-lean checkpointing (LUMI bills Storage TB-hours)**: Keep `checkpointing.max_to_keep: 1`, `checkpointing.keep_every: 99999999999999999` (zero permanent 2 GB `.keep` DCP copies), and at most 2 `eval/training_*/teacher_checkpoint.pth` snapshots per run (`midpoint + final`, ≤752 MB total); enforced mechanically across all `*lumi*.yaml` configs by `cam/tests/test_configs_and_schedulers.py`. `scripts/lumi/train_cam.sbatch` also auto-deletes `$OUT/ckpt/` (~2 GB FSDP2 resume shards) after clean completion once a final `teacher_checkpoint.pth` is verified (set `KEEP_FINAL_CKPT=1` to override). Always delete disposable smoke/cancelled run directories promptly.
- **Check prior paper/checkpoints before launching long baselines**: Always consult `paper/`, `logs/`, and `docs/EVAL_SUITE.md` before training a standard baseline from scratch (e.g., Standard Parametric DINOv3 100ep/400ep on balanced ImageNet-1K already has published numbers and saved checkpoints—reuse them to save GPU hours).
- **Minimum-GPU allocation rule**: Never allocate more GPUs than required to support the target global batch size and model VRAM. On LUMI MI250X (64 GB/GCD), ViT-B/16 at global BS `1,024` fits comfortably on **1 node / 8 GPUs (`train.batch_size_per_gpu=128`, ~35 GiB VRAM)** — prefer `--partition=standard-g --nodes=1 --time=2-00:00:00` (faster queue than `small-g`, saves ~29% GPU-hours vs. 32 GPUs) unless a larger model (e.g. ViT-L/H) or strict wall-clock deadline truly requires multi-node.
- **Cluster split**: Default to **LUMI** for large pre-training runs and **Fox** (`ec-thallesss@fox.educloud.no`) for downstream evaluations and lighter training runs (e.g. ImageNet-LT).
- For 1-epoch `dev-g` smoke runs, always pair `optim.epochs=1` with `optim.warmup_epochs=0` and `teacher.warmup_teacher_temp_epochs=1`.

---

## 4. LUMI GPU Partitions & 16 / 32 GPU Allocations

Each LUMI-G node has **8 MI250X GCDs** (`--gpus-per-node=8`), 56 usable CPU cores (`--cpus-per-task=56`), and 480 GB usable RAM. Per the [LUMI partition docs](https://docs.lumi-supercomputer.eu/runjobs/scheduled-jobs/partitions/):

| Partition | Allocation Unit | Max GPUs / Job | Max Walltime | Concurrency / Billing Notes | Use For |
|---|---|---|---|---|---|
| **`dev-g`** | Resource / node | Up to 32 nodes (16 node-hours max) | `03:00:00` | **1 job/user**, **2 jobs/project** concurrently | Debugging & smoke tests (8 / 16 / 32 GPUs) |
| **`small-g`** | Sub-node (resource) | **8 GPUs total** (across up to 4 nodes) | `3-00:00:00` | Billed by requested GPUs; may share node | 1–8 GPU jobs (evals, k-NN, linear, NYU depth, ADE20K, DAVIS, or 8-GPU runs >48h) |
| **`standard-g`** | Whole node | Up to 1,024 nodes | `2-00:00:00` | Whole-node billing (`--mem=0`); 2,728 total nodes | **Primary partition for all 16-GPU (2-node) and 32-GPU (4-node) pre-training** |

### Multi-Node Networking, FSDP2 & Caches (Required on LUMI)
- `SINGULARITYENV_NCCL_SOCKET_IFNAME=hsn0,hsn1,hsn2,hsn3` — routes RCCL over LUMI's Cray Slingshot HSN.
- `SINGULARITYENV_CXI_FORK_SAFE=1`, `SINGULARITYENV_CXI_FORK_SAFE_HP=1`, `SINGULARITYENV_FI_CXI_DISABLE_CQ_HUGETLB=1` — prevents CXI/Libfabric memory registration deadlocks when multi-worker PyTorch `DataLoader` forks child processes after `dist.init_process_group()`.
- `SINGULARITYENV_TORCH_NCCL_ASYNC_ERROR_HANDLING=1` — fails fast with diagnostics instead of silent hangs on collective timeouts.
- `SINGULARITYENV_MIOPEN_USER_DB_PATH=/tmp/miopen-$USER-$SLURM_JOB_ID` and `SINGULARITYENV_MIOPEN_CUSTOM_CACHE_DIR=/tmp/miopen-$USER-$SLURM_JOB_ID` — keeps MIOpen SQLite caches on node-local `/tmp` (avoids Lustre locking hangs).
- `SINGULARITYENV_OMP_NUM_THREADS=1` — prevents OpenMP oversubscription across 8 ranks per node.
- **FSDP2 Unified Comm Context & `SHARD_GRAD_OP` (`reshard_after_forward=False`)**: `cam/fsdp/ac_compile_parallelize.py` honors `SHARD_GRAD_OP` (`reshard_after_forward=False`, skipping backward prefetch) and binds `student` submodels (`backbone`, `cam_head`, `ibot_head`) to one shared `FSDPCommContext`. Keeping all submodels on one unified communication stream and eliminating concurrent backward `AllGather`/`ReduceScatter` streams on the shared RCCL communicator prevents multi-node (4-node / 32-GPU) GPU-stream deadlocks.

---

## 5. Launch Recipes

### Debugging Smoke Tests (`dev-g`, 1 job/user at a time)
```bash
# 16 GPUs (2 nodes x 8 GCDs)
sbatch --nodes=2 scripts/lumi/smoke_test.sbatch smoke_16gpu

# 32 GPUs (4 nodes x 8 GCDs)
sbatch --nodes=4 scripts/lumi/smoke_test.sbatch smoke_32gpu
```

### Production Pre-Training (`standard-g`, whole-node `--mem=0`)
```bash
# Default (Minimum-GPU Rule): 8 GPUs (1 node, global BS = 128 * 8 = 1024) on standard-g (~35 GiB VRAM, most GPU-hour efficient)
sbatch --partition=standard-g --nodes=1 --time=2-00:00:00 \
  scripts/lumi/train_cam.sbatch ot_cam_vitb_100ep cam/configs/train/ot_cam_vitb_100ep_lumi.yaml \
  train.batch_size_per_gpu=128

# Multi-node (ONLY when model VRAM or global batch size genuinely requires 16/32 GPUs, e.g., ViT-L/H):
# 16 GPUs (2 nodes, global BS = 64 * 16 = 1024)
sbatch --partition=standard-g --nodes=2 --time=36:00:00 \
  scripts/lumi/train_cam.sbatch ot_cam_vitl_100ep cam/configs/train/ot_cam_vitb_100ep_lumi.yaml \
  train.batch_size_per_gpu=64

# 32 GPUs (4 nodes, global BS = 32 * 32 = 1024)
sbatch --partition=standard-g --nodes=4 --time=24:00:00 \
  scripts/lumi/train_cam.sbatch ot_cam_vitl_100ep_32g cam/configs/train/ot_cam_vitb_100ep_lumi.yaml \
  train.batch_size_per_gpu=32
```

### Single-Node / Evaluation Jobs (`small-g`, ≤8 GPUs total)
```bash
# 8 GPUs (1 node) on small-g (up to 3 days)
sbatch --partition=small-g --nodes=1 --mem=480G --time=48:00:00 \
  scripts/lumi/train_cam.sbatch ot_cam_8g cam/configs/train/ot_cam_vitb_100ep_lumi.yaml
```

---

## 6. Verified Multi-Node Throughput & VRAM (ViT-B/16 OT-CAM, Eager BF16)

Measured on LUMI-G MI250X (`standard-g` 50-step steady-state window iters 21–40, post-MIOpen warmup, `train.compile=false`, `ot_cam_vitb_100ep_lumi.yaml`, global batch size 1,024, commit `12b7357`):

| Configuration | Nodes × GCDs | Local BS | Global BS | Steady-State Iter Time | Throughput | Peak VRAM / GCD | Est. 100 ep (125K it) |
|---|---|---|---|---|---|---|---|
| **16 GPUs** (`24645686`) | 2 × 8 | 64 | 1,024 | **0.795 s/iter** (`data: 0.0003s`) | ~1,288 img/s | **18,591 MB** (~18.2 GiB) | ~27.6 h |
| **32 GPUs** (`24645685`) | 4 × 8 | 32 | 1,024 | **0.516 s/iter** (`data: 0.0002s`) | ~1,985 img/s | **10,217 MB** (~10.0 GiB) | ~17.9 h |

- **32-GPU `dev-g` smoke verification (`24645684`)**: completed 10/10 steps in `2m 08s` (`ExitCode 0:0`), loss `12.7720 → 11.9477`, peak VRAM `10,217 MB/GCD`, all 32 FSDP2 `.distcp` checkpoint shards and all 13 `.npy` memory buffers saved cleanly.
- **Scaling**: 32 GPUs provides a **1.54×** wall-clock speedup over 16 GPUs at matched global batch size 1,024 while cutting peak VRAM per GCD from 18.2 GiB to 10.0 GiB, fitting a full 100-epoch ViT-B/16 pre-training run comfortably inside a single 24-hour `standard-g` allocation.

---

## 7. Official LUMI References
- **PyTorch on LUMI (EasyBuild / Singularity containers & recipes):** https://lumi-supercomputer.github.io/LUMI-EasyBuild-docs/p/PyTorch/
- **LUMI Slurm Partitions & Billing:** https://docs.lumi-supercomputer.eu/runjobs/scheduled-jobs/partitions/
