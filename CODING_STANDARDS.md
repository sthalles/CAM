# Coding Standards

Judgement-based standards enforced during `/code-review`. Mechanical lint/test checks live in `pyproject.toml`, `cam/tests/`, and CI.

## Core Method Invariants

- **Preserve Partitioned Sinkhorn-Knopp Loss**: Changes to memory routing or eviction must leave the multi-task (`num_tasks`) random-partitioned Sinkhorn-Knopp student–teacher loss untouched to prevent mode collapse (see `docs/adr/0003-dustbin-uot-memory-routing.md`).
- **Keep code, glossary, and ADRs 1-to-1**: Use canonical terms from `GLOSSARY.md` (avoid deprecated synonyms like "Content-Addressable Memory" or "Semantic Razor"). Do not introduce dead projection-head parameters or inactive eviction modules.
- **Meta-init & FSDP buffer safety**: Register memory counters, pointers, and label buffers as floating-point tensors so `train.py`'s `NaN` meta-init check never overflows, and broadcast every mutable memory buffer from Rank 0.
- **Zero-overhead opt-out & fallback contracts**: Opted-out head/memory features (e.g., `head_learnable_logit_scale: false`) must return `None` rather than identity tensors that upcast `bf16` logits to `fp32` or attach extra autograd nodes; optional auxiliary routing inputs (`proto_embeds`) must guard fallback paths before matmuls.
- **Sync `train.py` source snapshots**: Whenever adding or removing modules under `cam/layers/` or `cam/loss/`, verify `train.py`'s startup `shutil.copyfile` list stays consistent.

## Cluster & Data Safety

- **GitHub-synced multi-cluster deployment**: Deploy via `bash scripts/push_and_sync.sh` (commit locally -> GitHub `origin` -> cluster `git pull` -> tests) rather than ad-hoc file copies or direct SSH pushes.
- **Strict cluster write boundaries**: Keep code/persistent environments under project homes (`/project/project_465003462/thalles/CAM` on LUMI, `/cluster/projects/nn8104k/homes/silvatha/` on Olivia, `/fp/projects01/ec35/homes/ec-thallesss/` on Fox) and outputs only under scratch/work (`LUMI /scratch`, `Olivia /cluster/work`, `Fox runs/`). Never store persistent venvs on Olivia's auto-purging `/cluster/work` or touch other users' files.
- **Controlled parity & I/O hygiene**: Match global batch size (`1,024`) and per-GPU batch size (`koleo_loss_distributed=false`) within every controlled comparison; serialize heavy tar-reading jobs on shared nodes (e.g., Fox `gpu-11`) with `--dependency=afterany`.
- **Read-only dataset mounts & shared SLURM env**: Treat all dataset directories as strictly read-only during training/eval jobs (fail fast with staging instructions if index lists are missing), and source `scripts/lumi/_common_env.sh` in LUMI eval launchers rather than duplicating container/NCCL/MIOpen exports.
- **Non-disruptive overlay dependencies**: Avoid introducing hard third-party imports in eval or helper scripts while live SLURM jobs have `cam-env.sqsh` mounted; provide a stdlib fallback until the overlay can be safely rebuilt between runs.
