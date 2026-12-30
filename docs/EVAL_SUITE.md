# Frozen Evaluation Suite & Prior IEEE TIP Config Audit

Complete reference for auditing prior IEEE TIP configurations/results against the shared OT-CAM scaffold and running every global and dense frozen evaluation benchmark. For all completed OT-CAM, `MaSSL++`, and Parametric DINOv3 experimental tables, see [RESULTS.md](RESULTS.md).

---

## 1. Audit of Prior IEEE TIP Configs, Logs & Manuscript

Cross-checked against repository root artifacts ([config.yaml](../config.yaml), [depth_config.yaml](../depth_config.yaml), [segmentation_config.yaml](../segmentation_config.yaml)), prior training/evaluation logs under `logs/`, and the prior submission (`paper/CAM___IEEE_Journal_Paper__T_IP_.pdf`).

### 1.1 Pre-Training Scaffold Parity & Logged Gaps

| Component | Prior IEEE TIP DINOv3 (`logs/dinov3_vitb_400ep.txt`) | Prior IEEE TIP CAM (`config.yaml`) | OT-CAM LUMI (`ot_cam_vitb_100ep_lumi.yaml`) | Audit Finding / Action |
|---|---|---|---|---|
| **Backbone** | `vit_base`, patch 16, RoPE (`base=100`, `separate`, `bf16`), `drop_path=0.1`, `layerscale=1e-5`, 0 storage tokens | Identical | Identical | Exact parity. |
| **Optimizer & LR** | AdamW (`0.9, 0.999`), `lr=1e-3` (`sqrt_wrt_1024`), `wd: 0.04→0.4`, `warmup=10`, `clip_grad=3.0`, `layerwise_decay=0.9`, `patch_embed_lr_mult=0.2` | Identical | Identical | Exact parity. |
| **Losses & Crops** | DINO (`1.0`) + iBOT (`1.0`, separate head, `mask_prob=0.5`, ratio `0.1–0.5`) + KoLeo (`0.1`, non-distributed); 2×224 + 8×96 | Identical + Partitioned Sinkhorn-Knopp (`num_tasks=8`) | Identical + Partitioned Sinkhorn-Knopp (`num_tasks=8`) | **Gap logged:** prior paper omitted Partitioned Sinkhorn-Knopp, iBOT, and KoLeo from Section IV; must disclose in ICML manuscript. |
| **Per-GPU Batch Size (KoLeo)** | `batch_size_per_gpu: 128` (8 GPUs, global BS 1,024) | `batch_size_per_gpu: 32` (32 GPUs, global BS 1,024) | `batch_size_per_gpu: 32` (32 GPUs on `standard-g`) or `128` (8 GPUs on `small-g`, matched per regime) | **Confound logged:** `koleo_loss_distributed=false` computes KoLeo over local per-GPU batch. Match per-GPU batch size within every controlled regime. |
| **Class Memory** | Parametric `last_layer` (`65,536 × 256`) | Heuristic AIAD (`K=65,536`, `B_upd=512`, `rho=0.15`, `mu=0.92`, `dedup_threshold=0.95`) | Dustbin UOT + Clock (`K=65,536`, `B_upd=512`, `rho=0.30`, `mu=0.92`, `max_age_mult=4.0`, no dead `last_layer`) | Eliminates 67.1M dead head weights, hard 15% cap, 8-partition sensing blind spot, and obsolete dedup fields. |
| **Patch Memory** | Parametric `last_layer` (`65,536 × 256`) | `K=8,192`, `B_upd=64`, `partition=512`, `rho=0.15`, `mu=0.90` | `K=32,768–65,536`, `B_upd=512–1,024`, `partition=1,024–2,048`, `mu=0.75–0.85`, `max_age_mult=2.0–3.0` | **Root cause of dense regression:** 8× smaller Patch Memory vocabulary & 8–16× lower update rate caused NYU Depth & ADE20K drop. |

### 1.2 Controlled `MaSSL++` (Passive FIFO) Baseline Specification

Our controlled Passive FIFO runs (`fifo_vitb_100ep`, `fifo_vitb_in1k_skewed`, `fifo_in1k_lt`) are designated **`MaSSL++`** — ICML 2024 MaSSL (`paper/5407_Learning_from_Memory_Non_.pdf`) upgraded onto the exact shared OT-CAM / DINOv3 scaffold so that **`MaSSL++` vs. `OT-CAM` isolates memory routing and eviction with zero architectural or loss confounds**:

| Component | Original **MaSSL** (ICML 2024) | **`MaSSL++`** (Controlled Passive FIFO Baseline) |
|---|---|---|
| **Class Memory (`[CLS]`)** | Non-parametric FIFO queue (`K = 65,536`, 256-d $\ell_2$-normalized) | Identical FIFO queue (`K_G = 65,536`, `B_G = 512`, `routing_mode=fifo`, `eviction_mode=fifo`) |
| **Patch Memory (iBOT MIM)** | *None* (`[CLS]` token only) | **Added**: 32K FIFO Patch Memory (`K_L = 32,768`, `B_L = 512`, `partition_size = 1,024`) + separate iBOT head (`mask_prob = 0.5`, `mask_ratio = [0.1, 0.5]`, weight `1.0`) |
| **Target Normalization & Regularizers** | Plain sharpened `softmax(cos / tau_t)` over random blocks (`N_b = 16,384`); no Sinkhorn, no KoLeo | **Added**: 3-iteration **Partitioned Sinkhorn-Knopp** (`num_tasks = 8`, `partition_size = 4,096` global / `1,024` patch) + **KoLeo** (`weight = 0.1`) |
| **Backbone & Multi-Crop** | Classic ViT-B/16 (learned abs pos-emb), `2×224 + 10×96`, AdamW `lr = 1e-5` (no warmup) | **Upgraded**: DINOv3 ViT-B/16 (RoPE `base=100`, `LayerScale = 1e-5`, `drop_path = 0.1`), `2×224 + 8×96`, AdamW `lr = 1e-3` (10-ep warmup, `layerwise_decay = 0.9`, `patch_embed_lr_mult = 0.2`, `clip_grad = 3.0`) |
| **Difference vs. OT-CAM** | — | **Only** `fifo/fifo` vs. OT-CAM's **Dustbin UOT** routing, **Transport-Weighted Centroid Refinement**, and **OT-Load Clock Eviction** |

### 1.3 Existing Reference Numbers (Reuse — Do Not Re-Run Balanced DINOv3 From Scratch)

Per project compute policy, **do not launch Standard Parametric DINOv3 balanced ImageNet-1K 100-epoch or 400-epoch pre-training from scratch** — reference results are already recorded from the prior IEEE TIP runs (and checkpoints can be evaluated directly if any extra metric is needed):

- **DINOv3 ViT-B/16 (100 ep)**: IN-1K Linear `79.1%`, k-NN `76.9%`; ROx M/H `34.8 / 13.4`, RPar M/H `64.6 / 39.2`; DAVIS 2017 `(J&F)_m = 59.6`; Copydays Strong `82.5`; ADE20K Linear `mIoU = 37.95` (`logs/DINOv3_linear_ADE20k_100ep_log.txt`).
- **DINOv3 ViT-B/16 (400 ep)**: IN-1K Linear `80.8%`, k-NN `78.8%`; ROx M/H `39.6 / 12.6`, RPar M/H `66.0 / 39.9`; DAVIS 2017 `(J&F)_m = 60.5`; Copydays Strong `85.7`; Transfer Avg `83.3%`; ADE20K Linear `mIoU = 40.71` (`logs/linear_ADE20k_400ep_log.txt`); NYU Depth Linear `a1=0.790, abs_rel=0.163, rmse=0.517` (`logs/dinov3_vitb_400ep.txt`).
- **Prior IEEE TIP CAM ViT-B/16 (AIAD, `K_L=8,192, B_L=64`)**:
  - 100 ep: IN-1K `79.5 / 78.0`, ADE20K `mIoU = 37.02`, NYU Depth `a1=0.757, abs_rel=0.175, rmse=0.551`, DAVIS `63.7`.
  - 400 ep: IN-1K `81.0 / 79.3`, ADE20K `mIoU = 38.46`, NYU Depth `a1=0.755, abs_rel=0.177, rmse=0.550`, DAVIS `61.5`.
- **Exception (new regime never run before)**: `ParametricDINOMetaArch` IS run on **ImageNet-LT** (`dinov3_in1k_lt`, 45,200 steps on `small-g`, ~140 GPU-hours) because no prior DINOv3 ImageNet-LT checkpoint exists.

### 1.4 Prior Checkpoints Registry (Check Before Launching Any Baseline)

| Baseline Model | Regime / Schedule | Paper/Log Metrics Available? | Checkpoint Location |
|---|---|---|---|
| **Parametric DINOv3 ViT-B/16** | Balanced IN-1K, 100 ep | Yes (IN-1K `79.1 / 76.9`, ROx/RPar, DAVIS, Copydays, ADE20K) | *Pending copy from user* → `/scratch/project_465003462/thalles/CAM/baselines/dinov3_vitb_100ep.pth` |
| **Parametric DINOv3 ViT-B/16** | Balanced IN-1K, 400 ep | Yes (IN-1K `80.8 / 78.8`, Full suite incl. NYU Depth & ADE20K) | *Pending copy from user* → `/scratch/project_465003462/thalles/CAM/baselines/dinov3_vitb_400ep.pth` |
| **Prior IEEE TIP CAM ViT-B/16** | Balanced IN-1K, 100 / 400 ep | Yes (`logs/`, IEEE TIP PDF) | *Optional — pending user confirmation* |
| **MaSSL++ (Passive FIFO) ViT-B/16** | Balanced IN-1K, 100 ep | Complete (k-NN `78.08 / 78.09%`; Linear `79.61%` on Fox) | LUMI `/scratch/.../fifo_vitb_100ep/`, Fox `checkpoints/fifo_vitb_100ep/`, Local `experiments/fifo_vitb_100ep/` |
| **MaSSL++ (Passive FIFO) ViT-B/16** | Balanced IN-1K, 400 ep | No (only 50ep in prior paper) | *Pending confirmation / Ticket 08* |

### 1.5 Editorial & Protocol Mismatches Logged for ICML Manuscript

1. **Transfer Learning Dataset Mismatch**: Prior Section V-D prose listed `SUN397 [35]`, whereas Table IV reported **Food** (`CUB, Aircraft, Caltech, Pets, DTD, Food, Flowers, Cars`). `cam/eval/transfer.py` explicitly supports all 8 Table IV datasets (`Food-101` cited as Bossard et al., ECCV 2014) **plus** optional `SUN397` so the final table and prose match 1-to-1.
2. **Dense Evaluation Protocol Parity**:
   - **NYU Depth (`depth_config.yaml`)**: Linear head on `LAST` layer + `BatchNorm`, `256` bins, `min_depth=0.001, max_depth=10.0`, `WarmupOneCycleLR` (`38,400` iters, `warmup=12,800`), `lr=3e-4`, `bs=2 × 8 GPUs`, `SIGLOSS`, TTA enabled, `NYU_EIGEN` mask (`a1`, `abs_rel`, `rmse`).
   - **ADE20K (`segmentation_config.yaml`)**: Linear head on `LAST` layer + `SyncBatchNorm`, `150` classes, `WarmupOneCycleLR` (`40,000` iters, `warmup=1,500`), `lr=1e-3`, `wd=1e-3`, `bs=2 × 8 GPUs`, `512×512` random scale `[0.5, 2.0]` + crop + flip, sliding-window eval (`crop=512, stride=341`), `reduce_zero_label=true` (`mIoU`, `aAcc`, `mAcc`).
3. **IEEE TIP Reviewer Comments**: Pending upload by user. Once shared, append every reviewer critique and mapping to our controlled ablation matrix in `.scratch/ot-cam-icml/issues/03-audit-configs-and-wire-eval-suite.md`.

---

## 2. LUMI `/scratch` Dataset Availability Inventory

Verified on LUMI-G (`/scratch/project_465003462/data/`):

| Benchmark | Required Dataset | LUMI Status | Expected Path on LUMI |
|---|---|---|---|
| **ImageNet-1K Linear & k-NN** | `IN1k` (`train.idx.json`, `val.idx.json`, `.tar` shards) | **Available now** | `/scratch/project_465003462/data/IN1k` |
| **ImageNet-LT / Skewed Splits** | `IN1k` (`lt_train.json`, `lt_val.json`, `synset_match.json`) | **Available now** | `/scratch/project_465003462/data/IN1k` |
| **PASCAL VOC 2012** (optional) | `voc2012` | **Available now** | `/scratch/project_465003462/data/voc2012` |
| **NYU Depth v2** | `NYU` (`nyu_train.txt`, `nyu_test.txt`, images + depth PNGs) | **Needs staging** | `/scratch/project_465003462/thalles/data/NYU` |
| **ADE20K** | `ADEChallengeData2016` (`images/`, `annotations/`, `ADE20K_object150_{train,val}.txt`) | **Needs staging** | `/scratch/project_465003462/thalles/data/ADEChallengeData2016` |
| **DAVIS 2017** | `DAVIS-2017-trainval-480p` (`JPEGImages/480p`, `Annotations/480p`, `ImageSets/2017/val.txt`) | **Needs staging** | `/scratch/project_465003462/thalles/data/DAVIS` |
| **ROxford5k / RParis6k** | `roxford5k`, `rparis6k` (`jpg/`, `gnd_*.pkl`) | **Needs staging** | `/scratch/project_465003462/thalles/data/retrieval` |
| **INRIA Copydays** | `copydays` (`original/`, `strong/`, optional `distractors/`) | **Needs staging** | `/scratch/project_465003462/thalles/data/copydays` |
| **8-Dataset Transfer Learning** | `CUB200`, `FGVCAircraft`, `Caltech101`, `Pets`, `DTD`, `Food101`, `Flowers102`, `StanfordCars` (+ optional `SUN397`) | **Needs staging** | `/scratch/project_465003462/thalles/data/transfer` |

> **Note:** `/scratch/project_465002860` expires in 7 days and contains only `IN1k`, `cityscapes`, `videomix2m`, and medical pathology datasets (none of NYU/ADE20K/DAVIS/ROx/RPar/Copydays). Stage all new evaluation datasets under `/scratch/project_465003462/thalles/data/` (never `/project`). For ADE20K, after extracting `ADEChallengeData2016`, run `python cam/eval/generate_ade20k_lists.py --root /scratch/project_465003462/thalles/data/ADEChallengeData2016`.

---

## 3. Parameterized LUMI `small-g` Evaluation Launchers

Every launcher accepts `<EVAL_NAME> <CONFIG_YAML> <CKPT_PATH>` (supporting both consolidated `teacher_checkpoint.pth` and full FSDP2 DCP checkpoint directories `ckpt/<iter>`) and writes structured CSV/JSON outputs under `/scratch/project_465003462/thalles/CAM/eval/<EVAL_NAME>/`:

| Benchmark | SLURM Launcher | Eval Module | Key Output File |
|---|---|---|---|
| **ImageNet-1K k-NN + Linear** | `scripts/lumi/eval_in1k.sbatch` | `cam.eval.knn`, `cam.eval.linear` | `knn/results-knn.csv`, `linear/results-linear.csv` |
| **ImageNet-LT / Skewed Splits** | `scripts/lumi/eval_lt_splits.sbatch` | `cam.eval.knn`, `cam.eval.linear` | `knn/results-knn.csv`, `linear/results-linear.csv` |
| **NYU Depth Linear** | `scripts/lumi/eval_depth_nyu.sbatch` | `cam.eval.depth.run` | `nyu_depth/results-depth.csv` |
| **ADE20K Linear Segmentation** | `scripts/lumi/eval_ade20k.sbatch` | `cam.eval.segmentation` | `ade20k/results-semantic-segmentation.csv` |
| **DAVIS 2017 Video Seg.** | `scripts/lumi/eval_davis.sbatch` | `cam.eval.davis` | `davis2017/results-davis2017.csv` |
| **ROx / RPar + Copydays** | `scripts/lumi/eval_retrieval_copydays.sbatch` | `cam.eval.retrieval` | `retrieval/results-retrieval.csv` |
| **8-Dataset Transfer** | `scripts/lumi/eval_transfer.sbatch` | `cam.eval.transfer` | `transfer/results-transfer.csv` |
| **Submit All Available** | `scripts/lumi/submit_eval_suite.sh` | Dispatches all staged suites | Logs skipped unstaged datasets |

### Example Usage

```bash
# Balanced ImageNet-1K k-NN + Linear on small-g (8 GPUs)
sbatch scripts/lumi/eval_in1k.sbatch ot_cam_100ep_in1k \
  /scratch/project_465003462/thalles/CAM/ot_cam_vitb_100ep/config.yaml \
  /scratch/project_465003462/thalles/CAM/ot_cam_vitb_100ep/eval/training_124999/teacher_checkpoint.pth

# Submit every evaluation whose dataset is staged on LUMI
bash scripts/lumi/submit_eval_suite.sh ot_cam_100ep \
  /scratch/project_465003462/thalles/CAM/ot_cam_vitb_100ep/config.yaml \
  /scratch/project_465003462/thalles/CAM/ot_cam_vitb_100ep/eval/training_124999/teacher_checkpoint.pth
```
