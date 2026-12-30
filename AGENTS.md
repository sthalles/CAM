# CAM (Complexity-Adaptive Memory)

## Agent skills

### Issue tracker

Local markdown files under `.scratch/<feature-slug>/`. See `docs/agents/issue-tracker.md`.

### Triage labels

Default five canonical roles (`needs-triage`, `needs-info`, `ready-for-agent`, `ready-for-human`, `wontfix`). See `docs/agents/triage-labels.md`.

### Domain docs

Single-context (`GLOSSARY.md` and `docs/adr/` at the repo root). See `docs/agents/domain.md`.

## Cluster & Compute Policy (Mandatory)

1. **Minimum-GPU Allocation**: Allocate the fewest GPUs that fit global batch size and model VRAM (ViT-B/16 pre-training BS `1,024`: 1 node / 8 GPUs on LUMI `standard-g`, 2× GH200 on Olivia `accel`; frozen dense/retrieval/transfer probes BS `16`: 1 GPU). Scale to more GPUs only when model size/VRAM requires it.
2. **Cluster Split**: Default to **LUMI** and **Olivia** (`nn8104k`, GH200) for pre-training, and **Fox** (`ec35`, downstream datasets pre-staged) for evaluations and opportunistic lighter training.
3. **Prior-Work & Cost Gate**: P0 Experiments -> P1 Evaluations -> P2 Writing. Consult `docs/EVAL_SUITE.md` and `paper/` to reuse completed baselines (e.g., Standard DINOv3 100ep/400ep), and confirm >200 GPU-hour or 16+ GPU jobs before submitting.
4. **Storage Hygiene**: LUMI and Olivia bill compute and storage — keep `max_to_keep: 1`, sparse eval snapshots (enforced by `cam/tests/test_configs_and_schedulers.py`), prune finished `ckpt/` and failed dirs promptly, and back up key checkpoints locally under gitignored `experiments/`.

## Operational References

- **Deploy & monitor all clusters**: Run `bash scripts/push_and_sync.sh` (local `bash -n` + GitHub push + auto-sync/test across open SSH sockets) and `bash scripts/check_clusters.sh`.
- **LUMI cluster** (`cam-env.sqsh`, `dev-g`/`small-g`/`standard-g`, `IN1k` layout, CXI auto-resume, multi-node hang bisection): see `docs/LUMI.md`.
- **Olivia & Fox clusters** (GH200 `pytorch_25.12-py3.sif`, RAM billing, `/cluster/work` purge rule, Fox `pt2` env, staged downstream datasets, shared-node I/O rule): see `docs/OLIVIA_AND_FOX.md`.
- **Baselines, results & eval suite** (`MaSSL++` spec, prior IEEE TIP audit, reusable checkpoints, eval launchers, live results tables): see `docs/EVAL_SUITE.md` and `docs/RESULTS.md`.
