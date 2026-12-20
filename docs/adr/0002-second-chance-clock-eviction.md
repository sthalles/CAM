# Second-Chance (Clock) Eviction with Staleness Cap

We replace pure FIFO overwrite in the memory queue with $O(1)$ **OT-Load Clock Eviction** bounded by a **Staleness Cap** (`max_age`). Each step's **Dustbin Unbalanced Optimal Transport** plan provides every slot's transport mass $w_j$ for free; when `queue_ptr` reaches a slot that recently received transport mass above threshold and is younger than `max_age`, the clock pointer grants it a second chance rather than blindly overwriting an actively denoised prototype.

## Considered Options

- **Pure FIFO**: $O(1)$ and drift-safe, but ignores active refinement and destroys frequently denoised prototypes after a single queue turnover.
- **Unbounded LRU / LFU**: Preserves active prototypes indefinitely, risking severe representation drift ("black hole" anchors) as the SSL encoder evolves over 400 epochs.
- **Slot-to-slot OT eviction**: Reintroduces $O(K^2)$ pairwise similarity overhead across memory slots without bounding temporal drift.

## Consequences

- Actively refined prototypes survive beyond one queue cycle and track encoder drift via **Transport-Weighted Centroid Refinement**, while unhit slots recycle immediately in $O(1)$ time.
- The explicit `max_age` **Staleness Cap** prevents any prototype from persisting indefinitely out of sync with the backbone, particularly protecting fine-grained **Patch Memory** features on dense tasks.
