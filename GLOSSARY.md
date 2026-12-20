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

**OT-Load Clock Eviction**:
The $O(1)$ second-chance FIFO replacement policy driven by each slot's transport mass $w_j$ from **Dustbin Unbalanced Optimal Transport**, advancing past recently active slots up to a **Staleness Cap** and immediately recycling unhit or expired slots.
_Avoid_: Pure FIFO, Semantic Razor eviction

**Staleness Cap**:
The maximum age a refined prototype may persist under **OT-Load Clock Eviction** before forced recycling, bounding representation drift relative to the evolving encoder.
_Avoid_: Infinite retention

**Partitioned Sinkhorn-Knopp Loss**:
The multi-task (`num_tasks = 8`) random-partitioned Sinkhorn-Knopp self-distillation objective used for DINO and iBOT gradient updates, retained separately from **Dustbin Unbalanced Optimal Transport** routing to prevent mode collapse.
_Avoid_: Full-bank loss
