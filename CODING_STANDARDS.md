# Coding Standards

Judgement-based standards enforced during `/code-review`. Mechanical lint/test checks live in `pyproject.toml`, `cam/tests/`, and CI.

## Core Method Invariants

- **Preserve Partitioned Sinkhorn-Knopp Loss**: Changes to memory routing or eviction must leave the multi-task (`num_tasks`) random-partitioned Sinkhorn-Knopp student–teacher loss untouched to prevent mode collapse (see `docs/adr/0003-dustbin-uot-memory-routing.md`).
- **Keep code, glossary, and ADRs 1-to-1**: Use canonical terms from `GLOSSARY.md` (avoid deprecated synonyms like "Content-Addressable Memory" or "Semantic Razor"). Do not introduce dead projection-head parameters or inactive eviction modules.
- **Meta-init & FSDP buffer safety**: Register memory counters, pointers, and label buffers as floating-point tensors so `train.py`'s `NaN` meta-init check never overflows, and broadcast every mutable memory buffer from Rank 0.
- **Sync `train.py` source snapshots**: Whenever adding or removing modules under `cam/layers/` or `cam/loss/`, verify `train.py`'s startup `shutil.copyfile` list stays consistent.

## Cluster & Data Safety

- **GitHub-synced remote deployment**: Never sync code to LUMI with ad-hoc file copies or direct SSH pushes; commit locally, push to GitHub (`origin`), sync LUMI via `git pull origin <branch>`, and run unit tests before submitting SLURM jobs.
- **Strict LUMI write boundaries**: Write code only under `/project/project_465003462/thalles/CAM` and outputs/checkpoints/logs only under `/scratch/project_465003462/thalles/CAM`. Never edit or delete files belonging to other cluster users.
- **Read-only dataset mounts & shared SLURM env**: Treat all dataset directories as strictly read-only during training/eval jobs (fail fast with staging instructions if index lists are missing), and source `scripts/lumi/_common_env.sh` in LUMI eval launchers rather than duplicating container/NCCL/MIOpen exports.
- **Non-disruptive overlay dependencies**: Avoid introducing hard third-party imports in eval or helper scripts while live SLURM jobs have `cam-env.sqsh` mounted; provide a stdlib fallback until the overlay can be safely rebuilt between runs.
