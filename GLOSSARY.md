# CAM (Complexity-Adaptive Memory)

Domain vocabulary for Complexity-Adaptive Memory in self-supervised visual representation learning, aligned across the paper manuscript and codebase.

## Core Memory Concepts

**Complexity-Adaptive Memory (CAM)**:
A non-parametric self-supervised learning memory bank that decouples prototype capacity from dataset sampling frequency, allocating slots according to intrinsic geometric complexity rather than raw view counts.
_Avoid_: Content-Addressable Memory, Semantic Razor

**Class Memory**:
The **Complexity-Adaptive Memory** bank storing image-level (`CLS`) prototypes used by the DINO self-distillation objective across both global and local crops.
_Avoid_: Global-view memory

**Patch Memory**:
The **Complexity-Adaptive Memory** bank storing spatial token prototypes used by the masked patch prediction (iBOT) objective.
_Avoid_: Local-view memory

## Routing, Refinement, and Lifecycle

**Dustbin Unbalanced Optimal Transport (Dustbin UOT)**:
The full-bank, `no_grad` entropy-regularized optimal transport routing step governing **Complexity-Adaptive Memory** updates, combining exact query row marginals across all existing slots and an **Insertion Dustbin** with a KL marginal penalty on existing slots to prevent prototype collapse.
_Avoid_: Balanced Sinkhorn routing, heuristic AIAD gating, Semantic Razor

**Insertion Dustbin ($\varnothing$)**:
The slack column appended to the full-bank query–memory similarity matrix under **Dustbin Unbalanced Optimal Transport** with unconstrained capacity, absorbing novelty mass $q_{i,\varnothing}$ for queries that should be inserted as new prototypes rather than refined into existing slots.
_Avoid_: Overflow drop, miss bucket

**Dustbin Potential ($\tau_{\text{ins}}$)**:
The single scalar similarity score assigned to the **Insertion Dustbin**, slowly adapted across training steps to track a target long-run refinement rate while defining a uniform spherical covering radius within each batch.
_Avoid_: Per-slot threshold, gatekeeper threshold

**Transport-Weighted Centroid Refinement**:
The vectorized prototype update driven by the **Dustbin Unbalanced Optimal Transport** plan $Q$, aggregating matched batch queries per slot via $Q_{:,1..K}^\top Z$ and applying transport-mass-scaled exponential moving average smoothing.
_Avoid_: Last-write refinement, hard-capped refinement

**OT-Load Clock Eviction** / **Novelty-Protected Clock Eviction**:
The $O(1)$ second-chance FIFO replacement policy bounded by a **Staleness Cap**. Under `eviction_mode: clock`, recently refined slots with transport mass $w_j \ge \theta_{\text{clock}}$ receive a second chance; under `eviction_mode: novelty_clock`, hit-slot protection is disabled and newly inserted slots whose routing-space isolation is at or above the median among newly inserted queries start with `second_chance = 1.0`, giving rare/isolated prototypes $2\times$ the retention lifetime of borderline redundant insertions without fixed thresholds or labels.
_Avoid_: Pure FIFO, Semantic Razor eviction

**Backbone-Guided (`pre_head`) Routing**:
Running **Dustbin UOT** similarity sensing in the KoLeo-regularized pre-head backbone space (`cls_pre_head`, 768-d) rather than the Sinkhorn-sharpened projection head (`cls_after_head`, 256-d), while applying the resulting transport plan $Q$ to refine both the prototype and routing banks. Avoids projection-head mode collapse (`Many−Few` margin $32\times$ larger in backbone space).
_Avoid_: Post-head-only routing

**Learnable Cosine Logit Scale**:
A single learnable scalar temperature multiplier per memory bank (stored on `CAMHead` as a zero-weight-decay 1-D vector `logit_scale_gamma` for clean FSDP2 sharding), recovering the adaptive radial norm sharpness of parametric prototype layers at negligible parameter cost.
_Avoid_: Per-prototype norm weights

**Staleness Cap**:
The maximum age a refined prototype may persist under **OT-Load Clock Eviction** before forced recycling, bounding representation drift relative to the evolving encoder.
_Avoid_: Infinite retention

**Partitioned Sinkhorn-Knopp Loss**:
The multi-task (`num_tasks = 8`) random-partitioned Sinkhorn-Knopp self-distillation objective used for DINO and iBOT gradient updates, retained separately from **Dustbin Unbalanced Optimal Transport** routing to prevent mode collapse.
_Avoid_: Full-bank loss

## Controlled Baselines

**MaSSL++**:
The controlled **Passive FIFO** non-parametric memory baseline that upgrades MaSSL (Silva et al., ICML 2024) onto the exact shared OT-CAM / DINOv3 scaffold (`routing_mode: fifo`, `eviction_mode: fifo` in both banks), differing from OT-CAM solely by omitting **Dustbin UOT** routing, **Transport-Weighted Centroid Refinement**, and **OT-Load Clock Eviction**. Relative to ICML 2024 MaSSL (`[CLS]`-only FIFO queue with plain softmax over stochastic blocks on classic ViT), **MaSSL++** adds: (1) a second FIFO **Patch Memory** (`K_L = 32,768`, `B_L = 512`) with masked patch prediction (iBOT) and a dedicated patch head; (2) 3-iteration **Partitioned Sinkhorn-Knopp Loss** (`num_tasks = 8`) plus **KoLeo** regularization (`weight = 0.1`); and (3) the DINOv3 ViT-B/16 backbone and optimization recipe (RoPE, LayerScale, `drop_path = 0.1`, `2G@224 + 8L@96` multi-crop, AdamW `lr = 1e-3` with warmup and `layerwise_decay = 0.9`).
_Avoid_: Plain MaSSL (when referring to the upgraded dual-memory baseline), MaSSL-v2
