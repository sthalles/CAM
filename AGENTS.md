# CAM (Complexity-Adaptive Memory)

## Agent skills

### Issue tracker

Local markdown files under `.scratch/<feature-slug>/`. See `docs/agents/issue-tracker.md`.

### Triage labels

Default five canonical roles (`needs-triage`, `needs-info`, `ready-for-agent`, `ready-for-human`, `wontfix`). See `docs/agents/triage-labels.md`.

### Domain docs

Single-context (`GLOSSARY.md` and `docs/adr/` at the repo root). See `docs/agents/domain.md`.

## Cluster & Workflow Notes

- **Execution priority & compute gate**: P0 Experiments -> P1 Evaluations -> P2 Writing. Before submitting any 16+ GPU or >200 GPU-hour job, check prior baselines/checkpoints (`docs/EVAL_SUITE.md`), balance `small-g` vs. `standard-g`, and confirm total GPU-hour cost with the user.
- **Minimum-GPU allocation & cluster split**: Never allocate more GPUs than needed to support the global batch size and model memory (e.g., for ViT-B/16 at global BS `1,024`, allocate **1 node / 8 MI250X GPUs** with `bs=128` on `standard-g` or `small-g`, not 32 GPUs — saves ~29% GPU-hours). Default to **LUMI** for large pre-training runs and **Fox** for evaluations (and opportunistically lighter training runs like ImageNet-LT).
- **LUMI cluster** (GitHub-synced deploy via `scripts/lumi/sync_and_test.sh`, `cam-env.sqsh` overlay, `dev-g`/`small-g`/`standard-g` partitions, `IN1k` `quixdata` layout, `check_jobs.sh` status/GPU-hour balance & transient-fault auto-resume, multi-node hang bisection): see `docs/LUMI.md`.
- **Baselines & eval suite** (prior IEEE TIP configs/results, reusable checkpoints registry, LUMI `/scratch` dataset inventory, `small-g` eval launchers): see `docs/EVAL_SUITE.md`.
