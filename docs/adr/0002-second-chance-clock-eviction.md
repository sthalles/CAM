# Second-Chance (Clock) Eviction with Staleness Cap

We replace pure FIFO overwrite in the memory queue with $O(1)$ second-chance Clock eviction bounded by a **Staleness Cap** (`max_age`), supporting two regime-specific protection policies:

- **OT-Load Clock Eviction (`eviction_mode: clock`)**: Default for balanced datasets and **Patch Memory**. Each step's **Dustbin Unbalanced Optimal Transport** plan provides every slot's transport mass $w_j$ for free; when `queue_ptr` reaches a slot that recently received transport mass $w_j \ge \theta_{\text{clock}}$ and is younger than `max_age`, the clock pointer grants it a second chance rather than blindly overwriting an actively denoised prototype.
- **Novelty-Protected Clock Eviction (`eviction_mode: novelty_clock`)**: Used for imbalanced/long-tailed **Class Memory** (`ot_cam_vitb_in1k_lt_lumi.yaml`). Under severe class imbalance, protecting frequently-hit slots biases retention toward common head classes; instead, `novelty_clock` disables hit-slot second chances and initializes newly inserted slots whose routing-space isolation is at or above the median among newly inserted queries with `second_chance = 1.0`. Rare/isolated prototypes therefore survive two clock sweeps (up to `max_age`) while borderline redundant insertions recycle on sweep 1, with zero fixed thresholds.

## Considered Options

- **Pure FIFO**: $O(1)$ and drift-safe, but ignores prototype activity and novelty, mirroring raw stream frequency ($q_M \approx p_{\text{data}}$).
- **OT-Load Clock alone on long-tailed Class Memory**: Under heavy-tailed imbalance, hit-slot protection favors frequent head-class slots and can go dormant if `clock_hit_threshold` exceeds per-slot OT mass.
- **Unbounded LRU / LFU**: Preserves active prototypes indefinitely, risking severe representation drift ("black hole" anchors) as the SSL encoder evolves over 400 epochs.
- **Slot-to-slot OT eviction**: Reintroduces $O(K^2)$ pairwise similarity overhead across memory slots without bounding temporal drift.

## Consequences

- Both `clock` and `novelty_clock` remain strictly $O(1)$ amortized per step and enforce the explicit `max_age` **Staleness Cap** so no prototype persists out of sync with the evolving backbone.
- `clock` preserves actively refined **Patch Memory** and balanced **Class Memory** centroids; `novelty_clock` amplifies rare/tail slot share on long-tailed streams without labels or hand-tuned hit thresholds.
