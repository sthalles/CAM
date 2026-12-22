# CAM (Complexity-Adaptive Memory)

## Agent skills

### Issue tracker

Local markdown files under `.scratch/<feature-slug>/`. See `docs/agents/issue-tracker.md`.

### Triage labels

Default five canonical roles (`needs-triage`, `needs-info`, `ready-for-agent`, `ready-for-human`, `wontfix`). See `docs/agents/triage-labels.md`.

### Domain docs

Single-context (`GLOSSARY.md` and `docs/adr/` at the repo root). See `docs/agents/domain.md`.

## Cluster & Compute Policy (Mandatory)

1. **Minimum-GPU Allocation**: Never allocate more GPUs than required to support the target global batch size and model VRAM.
   - Example (ViT-B/16, global BS `1,024` on LUMI MI250X 64 GB): allocate **1 node / 8 GPUs** (`train.batch_size_per_gpu=128`, ~35 GiB VRAM, `--partition=standard-g --nodes=1 --time=2-00:00:00`), **not** 32 GPUs (saves ~29% GPU-hours).
   - Only scale to 16+ GPUs when model size (e.g., ViT-L/H), VRAM, or global batch size genuinely requires multiple nodes.
2. **Cluster Split (Soft Default)**:
   - **LUMI**: primary cluster for large pre-training experiments (`standard-g` preferred over `small-g` when 1-node whole-node jobs schedule faster).
   - **Fox** (`ec-thallesss@fox.educloud.no`): primary cluster for evaluations (all downstream datasets are staged under `/fp/projects01/ec35/data/`), and flexibly usable for lighter training runs (e.g., ImageNet-LT) to conserve LUMI GPU hours.
3. **Prior-Work & Cost Gate**: P0 Experiments -> P1 Evaluations -> P2 Writing. Before launching any 16+ GPU or >200 GPU-hour job, check `docs/EVAL_SUITE.md` and `paper/` so already-completed baselines (e.g., Standard DINOv3 100ep/400ep) are never re-trained from scratch, and confirm total GPU-hour cost with the user.
4. **Checkpoint Storage Hygiene (LUMI bills Storage TB-hours)**:
   - Keep `checkpointing.max_to_keep: 1`, `checkpointing.keep_every: 99999999999999999`, and at most 2 `eval/` teacher snapshots (`midpoint + final`) in all `*lumi*.yaml` configs (enforced by `cam/tests/test_configs_and_schedulers.py`).
   - Auto-prune `$OUT/ckpt/` (~2 GB FSDP2 resume shards) on clean completion (`scripts/lumi/train_cam.sbatch`), delete failed/disposable run dirs promptly, and back up important completed checkpoints locally under gitignored `experiments/` so nothing valuable is lost.

## Operational References

- **LUMI cluster** (GitHub-synced deploy via `scripts/lumi/sync_and_test.sh`, `cam-env.sqsh` overlay, `dev-g`/`small-g`/`standard-g` partitions, `IN1k` `quixdata` layout, `check_jobs.sh` status/GPU-hour balance & transient-fault auto-resume, multi-node hang bisection): see `docs/LUMI.md`.
- **Baselines & eval suite** (prior IEEE TIP configs/results, reusable checkpoints registry, LUMI `/scratch` dataset inventory, eval launchers): see `docs/EVAL_SUITE.md`.
