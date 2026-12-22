# Dustbin Unbalanced Optimal Transport for Full-Bank Memory Routing

We govern refine-vs-insert memory routing with full-bank (`[B_upd, K+1]`), `no_grad` **Dustbin Unbalanced Optimal Transport (Dustbin UOT)** on Rank 0, while keeping the existing **Partitioned Sinkhorn-Knopp Loss** (`num_tasks = 8` random partitions + support block) unchanged for student–teacher DINO/iBOT gradients to prevent mode collapse. In Dustbin UOT, exact row marginals split each teacher query's mass between existing slots $1..K$ (regularized by a KL column penalty whose dual potentials act as automatic anti-black-hole thresholds) and an unconstrained **Insertion Dustbin** ($\varnothing$) scored at $\tau_{\text{ins}} / \varepsilon + \ln(k_{\text{ot}})$—the log-multiplicity prior $+\ln(k_{\text{ot}})$ calibrates the unbounded, slowly adapted scalar **Dustbin Potential** $\tau_{\text{ins}} \in \mathbb{R}$ directly on the cosine-similarity scale so $k_{\text{ot}}$ candidate slots never outvote the dustbin or saturate $\tau_{\text{ins}}$ in late training.

## Considered Options

- **Dual-Threshold Heuristic AIAD Elastic DTR (superseded ADR 0001)**: Decomposing $\tau_k = \tau_{\text{global}} + \delta_k$ fixed the long-tail trap of unbounded per-slot AIAD, but still required heuristic `k_winners`, per-slot threshold buffers, and separate scatter pooling. We dropped it because Dustbin UOT subsumes per-slot anti-collapse thresholds via Sinkhorn dual potentials and vectorizes multi-view centroid pooling into a single $Q_{:,1..K}^\top Z$ matmul.
- **Hard-capped partitioned DTR (original `memory.py`)**: Slicing refinement to `int(B * 0.15)` capped lifespan gain at $1.18\times$, and sensing over 8 random 4,096-slot partitions missed the true nearest prototype with probability $(1 - 4096/65536)^8 = 59.7\%$.
- **Balanced Sinkhorn routing**: Forces every query onto existing slots (no novelty insertion mechanism) and uniform mass per slot (fighting complexity-adaptive compression).
- **Explicit pairwise deduplication (`SoftRedundancyMemory` / Semantic Razor)**: $O(K_{\text{part}}^2)$ overhead, disabled (`priority_ratio = 0.0`) in all reported runs, and removed.

## Consequences

- Memory routing searches 100% of the bank in < 1 ms on MI250X, eliminating the 59.7% partitioned false-miss blind spot while leaving the anti-collapse **Partitioned Sinkhorn-Knopp Loss** untouched.
- Per-slot `slot_thresholds` buffers are eliminated entirely (removing the eviction threshold reset bug surface), leaving only a single scalar $\tau_{\text{ins}}$ per memory bank.
- Provides a unified Optimal Transport theoretical framework for ICML linking memory allocation, Sinkhorn dual potentials, and downstream complexity-weighted self-distillation.
