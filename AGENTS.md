# CAM (Complexity-Adaptive Memory)

## Agent skills

### Issue tracker

Local markdown files under `.scratch/<feature-slug>/`. See `docs/agents/issue-tracker.md`.

### Triage labels

Default five canonical roles (`needs-triage`, `needs-info`, `ready-for-agent`, `ready-for-human`, `wontfix`). See `docs/agents/triage-labels.md`.

### Domain docs

Single-context (`GLOSSARY.md` and `docs/adr/` at the repo root). See `docs/agents/domain.md`.

## Cluster & Workflow Notes

- **Execution priority**: P0 Experiments (launch unblocked training first) -> P1 Evaluations -> P2 Writing (only after experiments and evals complete).
- **LUMI cluster** (GitHub-synced deploy via `scripts/lumi/sync_and_test.sh`, `cam-env.sqsh` overlay, `dev-g`/`small-g`/`standard-g` partitions, `IN1k` `quixdata` layout, `check_jobs.sh` status & transient-fault auto-resume, multi-node hang bisection): see `docs/LUMI.md`.
