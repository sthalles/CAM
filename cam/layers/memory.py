# memory.py
"""
Complexity-Adaptive Memory (CAM) with Dustbin Unbalanced Optimal Transport (Dustbin UOT)
and O(1) OT-Load Clock Eviction.

Architecture:
- Student–teacher self-distillation losses (DINO / iBOT) retain multi-task
  Partitioned Sinkhorn-Knopp Loss (`num_tasks` random partitions + support block)
  unchanged to prevent mode collapse.
- Memory routing (refine vs. insert) runs full-bank, `no_grad` Dustbin UOT on Rank 0
  over each query's exact top-k_ot nearest slots across the entire bank (eliminating
  partitioned false-miss blind spots), with an unconstrained Insertion Dustbin column
  at scalar Dustbin Potential `tau_ins` and upper-capacity Sinkhorn column potentials
  preventing black-hole collapse.
- Matched queries update prototypes via vectorized Transport-Weighted Centroid Refinement
  with mass-scaled EMA `mu^(w_u)`.
- Novel queries routed to the dustbin (`q_dustbin > 0.5`) are inserted via O(1)
  OT-Load Clock Eviction bounded by a Staleness Cap `max_age`.
"""

import math

import torch
import torch.distributed as dist
import torch.nn.functional as F

from .base import BaseMemory


def _segment_logsumexp(values: torch.Tensor, indices: torch.Tensor, num_segments: int) -> torch.Tensor:
    """Numerically stable logsumexp over sparse segment indices in [0, num_segments)."""
    seg_max = torch.full((num_segments,), -float("inf"), device=values.device, dtype=values.dtype)
    seg_max.scatter_reduce_(0, indices, values, reduce="amax", include_self=False)
    exp_shifted = torch.exp(values - seg_max[indices])
    seg_sum = torch.zeros((num_segments,), device=values.device, dtype=values.dtype)
    seg_sum.index_add_(0, indices, exp_shifted)
    return seg_max + torch.log(seg_sum.clamp_min(1e-30))


class Memory(BaseMemory):
    def __init__(
        self,
        K,
        partition_size,
        out_dim=256,
        num_tasks=1,
        threshold_initial=0.80,
        # --- Routing & Refinement ---
        routing_mode="dustbin_uot",  # "dustbin_uot" | "fifo" | "heuristic_aiad"
        routing_space="post_head",  # "post_head" | "pre_head"
        routing_dim=None,
        refinement_ratio=0.30,
        refinement_momentum=0.90,
        target_update_size=512,
        adapt_dustbin=True,
        threshold_min=0.0,
        threshold_max=1.05,
        # --- Dustbin UOT Hyperparameters ---
        ot_eps=0.02,
        ot_reg_m=0.5,
        ot_iters=5,
        ot_topk=16,
        ot_slot_capacity=4.0,
        # --- Eviction & Staleness Cap ---
        eviction_mode="clock",  # "clock" | "novelty_clock" | "fifo"
        max_age_multiplier=4.0,
        clock_hit_threshold=0.25,
        # --- Mechanism Disentanglement Ablation Switches ---
        apply_centroid_refinement=True,
        skip_refined_insertion=True,
        teacher_target_norm="sinkhorn_knopp",  # "sinkhorn_knopp" | "softmax"
        # --- Misc / Legacy Compatibility ---
        target_residual=0.01,
        k_winners=5,
        refinement_update=True,
        **ignored_kwargs,
    ):
        del ignored_kwargs
        super().__init__(
            K=K,
            partition_size=partition_size,
            out_dim=out_dim,
            num_tasks=num_tasks,
            threshold_initial=threshold_initial,
            routing_space=routing_space,
            routing_dim=routing_dim,
        )
        assert routing_mode in ("dustbin_uot", "fifo", "heuristic_aiad"), f"Unknown routing_mode: {routing_mode}"
        assert routing_space in ("post_head", "pre_head"), f"Unknown routing_space: {routing_space}"
        assert eviction_mode in ("clock", "novelty_clock", "fifo"), f"Unknown eviction_mode: {eviction_mode}"
        assert teacher_target_norm in ("sinkhorn_knopp", "softmax"), (
            f"Unknown teacher_target_norm: {teacher_target_norm}"
        )

        self.routing_mode = routing_mode
        self.eviction_mode = eviction_mode
        self.teacher_target_norm = str(teacher_target_norm)
        self._last_insert_second_chance = None
        self.refinement_ratio = float(refinement_ratio)
        self.refinement_momentum = float(refinement_momentum)
        self.target_update_size = int(target_update_size)
        self.adapt_dustbin = bool(adapt_dustbin)
        self.threshold_min = float(threshold_min)
        self.threshold_max = float(threshold_max)

        # Dustbin UOT params
        self.ot_eps = float(ot_eps)
        self.ot_reg_m = float(ot_reg_m)
        self.ot_iters = int(ot_iters)
        self.ot_topk = int(ot_topk)
        self.ot_slot_capacity = float(ot_slot_capacity)

        # Clock eviction & staleness cap
        self.max_age_multiplier = float(max_age_multiplier)
        self.clock_hit_threshold = float(clock_hit_threshold)

        # Mechanism ablation switches
        self.apply_centroid_refinement = bool(apply_centroid_refinement)
        self.skip_refined_insertion = bool(skip_refined_insertion)

        # Legacy / heuristic ablation params
        self.target_residual = float(target_residual)
        self.k_winners = int(k_winners)
        self.refinement_update = bool(refinement_update)

        # Timescale calibration from nominal turnover T = K / B_upd
        safe_update_size = max(1, self.target_update_size)
        self.nominal_turnover = float(self.K) / float(safe_update_size)
        self.dustbin_adapt_rate = 1.0 / self.nominal_turnover
        self.threshold_decay_rate = 1.0 / self.nominal_turnover
        self.max_age = self.max_age_multiplier * self.nominal_turnover
        self.usage_decay = math.pow(self.target_residual, safe_update_size / max(1, self.K))

        if dist.is_initialized():
            self.world_size = dist.get_world_size()
        else:
            self.world_size = 1

        if not dist.is_initialized() or dist.get_rank() == 0:
            print(
                f"--- CAM Config (K={K}, Update={target_update_size}, "
                f"Routing={routing_mode}/{routing_space}, Eviction={eviction_mode}, "
                f"TargetNorm={self.teacher_target_norm}) ---"
            )
            print(f"   Nominal Turnover : {self.nominal_turnover:.1f} steps (Max Age: {self.max_age:.1f})")
            print(f"   Target Refine Rho: {self.refinement_ratio} (Adapt tau_ins: {self.adapt_dustbin})")
            print(
                f"   Dustbin UOT      : eps={self.ot_eps}, reg_m={self.ot_reg_m}, "
                f"iters={self.ot_iters}, topk={self.ot_topk}, cap={self.ot_slot_capacity}"
            )

    @staticmethod
    def _scatter_weighted_sum(
        weights: torch.Tensor, values: torch.Tensor, inv_flat: torch.Tensor, num_slots: int
    ) -> torch.Tensor:
        weighted = (weights.unsqueeze(-1) * values.unsqueeze(1)).reshape(-1, values.shape[1])
        out = torch.zeros((num_slots, values.shape[1]), device=values.device, dtype=torch.float32)
        out.index_add_(0, inv_flat, weighted)
        return out

    @staticmethod
    def _ema_refine_bank(
        bank: torch.Tensor,
        act_slots: torch.Tensor,
        weighted_sums: torch.Tensor,
        keep: torch.Tensor,
    ) -> None:
        centroids = F.normalize(weighted_sums, dim=1, eps=1e-8)
        old_protos = bank[:, act_slots].float().T
        updated = F.normalize(keep * old_protos + (1.0 - keep) * centroids, dim=1, eps=1e-8)
        bank[:, act_slots] = updated.T.to(bank.dtype)

    @torch.no_grad()
    def _solve_dustbin_uot_full(
        self,
        query_embeds: torch.Tensor,
        proto_embeds: torch.Tensor | None = None,
    ):
        """
        Full-bank Dustbin Unbalanced Optimal Transport on Rank 0.

        Searches 100% of the routing bank (`Z_route @ M_route`), extracts each query's
        exact top-k_ot nearest slots, and solves log-domain Partial/Unbalanced Sinkhorn.
        When `routing_space == "pre_head"` and `proto_embeds` is provided alongside
        backbone `query_embeds`, `query_embeds` are matched against `self.routing_queue`
        while `proto_embeds` are aggregated under the exact same transport plan. If
        `proto_embeds is None`, falls back cleanly to `self.queue` so callers passing
        post-head embeddings never hit a dimension mismatch.
        """
        Z_route = F.normalize(query_embeds.detach().float(), dim=1, eps=1e-8)
        use_pre_queue = (
            proto_embeds is not None
            and self.routing_space == "pre_head"
            and self.routing_queue is not None
        )
        Z_proto = Z_route if proto_embeds is None else proto_embeds.detach().float()
        B, D_route = Z_route.shape
        D_proto = Z_proto.shape[1]
        device = Z_route.device
        if B == 0:
            return (
                torch.empty(0, dtype=torch.long, device=device),
                torch.empty(0, dtype=torch.float32, device=device),
                torch.empty((0, D_proto), dtype=torch.float32, device=device),
                torch.empty((0, D_route), dtype=torch.float32, device=device) if use_pre_queue else None,
                torch.empty(0, dtype=torch.float32, device=device),
                torch.empty(0, dtype=torch.float32, device=device),
            )

        M_route = self.routing_queue.float() if use_pre_queue else self.queue.float()  # [D_route, K]
        sims_full = torch.matmul(Z_route, M_route)  # [B, K] — full-bank exact search

        k_ot = min(self.ot_topk, self.K)
        topk_sims, topk_idx = torch.topk(sims_full, k=k_ot, dim=1)  # [B, k_ot]
        max_sim = topk_sims[:, 0]

        unique_slots, inv_idx = torch.unique(topk_idx, return_inverse=True)
        U = unique_slots.numel()

        eps = max(self.ot_eps, 1e-6)
        tau_ins = self.dustbin_threshold.float()
        L_slots = topk_sims / eps  # [B, k_ot]
        # Log-multiplicity prior +log(k_ot) calibrates tau_ins directly on the cosine-similarity
        # scale so k_ot slots at similarity s balance the dustbin (q_dustbin = 0.5) at s = tau_ins.
        L_dustbin = torch.full(
            (B, 1),
            tau_ins.item() / eps + math.log(max(k_ot, 1)),
            device=device,
            dtype=torch.float32,
        )

        g = torch.zeros((U,), device=device, dtype=torch.float32)
        log_c_max = math.log(max(self.ot_slot_capacity, 1e-6))
        gamma = (self.ot_reg_m / (self.ot_reg_m + eps)) if self.ot_reg_m > 0.0 else 1.0

        inv_flat = inv_idx.reshape(-1)
        L_flat = L_slots.reshape(-1)

        for _ in range(self.ot_iters):
            row_logits = torch.cat([L_slots + g[inv_idx], L_dustbin], dim=1)  # [B, k_ot + 1]
            f = -torch.logsumexp(row_logits, dim=1)  # [B]

            log_col = _segment_logsumexp(f.repeat_interleave(k_ot) + L_flat, inv_flat, U)
            g = torch.clamp(gamma * (log_c_max - log_col), max=0.0)

        # Final row projection so P_slots.sum(1) + q_dustbin == 1.0
        row_logits = torch.cat([L_slots + g[inv_idx], L_dustbin], dim=1)
        f = -torch.logsumexp(row_logits, dim=1)

        P_slots = torch.exp(f.unsqueeze(1) + L_slots + g[inv_idx])  # [B, k_ot]
        q_dustbin = torch.exp(f + L_dustbin.squeeze(1)).clamp(0.0, 1.0)  # [B]

        # Aggregate mass & weighted queries per unique slot
        P_flat = P_slots.reshape(-1)
        slot_mass = torch.zeros((U,), device=device, dtype=torch.float32)
        slot_mass.index_add_(0, inv_flat, P_flat)

        slot_weighted_proto_sum = self._scatter_weighted_sum(P_slots, Z_proto, inv_flat, U)
        slot_weighted_route_sum = (
            self._scatter_weighted_sum(P_slots, Z_route, inv_flat, U) if use_pre_queue else None
        )

        return unique_slots, slot_mass, slot_weighted_proto_sum, slot_weighted_route_sum, q_dustbin, max_sim

    @torch.no_grad()
    def solve_dustbin_uot(self, teacher_embeds: torch.Tensor):
        """Backward-compatible 4-tuple wrapper around `_solve_dustbin_uot_full`."""
        unique_slots, slot_mass, slot_weighted_proto_sum, _, q_dustbin, _ = self._solve_dustbin_uot_full(
            teacher_embeds
        )
        return unique_slots, slot_mass, slot_weighted_proto_sum, q_dustbin

    @torch.no_grad()
    def _route_and_refine_dustbin_uot(
        self,
        teacher_embeds: torch.Tensor,
        routing_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Executes Dustbin UOT routing, Transport-Weighted Centroid Refinement, and tau_ins adaptation."""
        B = teacher_embeds.shape[0]
        device = teacher_embeds.device
        use_pre_queue = self.routing_space == "pre_head" and self.routing_queue is not None and routing_embeds is not None

        if use_pre_queue:
            unique_slots, slot_mass, slot_weighted_sum, slot_weighted_route_sum, q_dustbin, max_sim = (
                self._solve_dustbin_uot_full(routing_embeds, proto_embeds=teacher_embeds)
            )
        else:
            unique_slots, slot_mass, slot_weighted_sum, slot_weighted_route_sum, q_dustbin, max_sim = (
                self._solve_dustbin_uot_full(teacher_embeds)
            )

        # 1. Transport-Weighted Centroid Refinement
        active = slot_mass > 1e-4
        if active.any():
            act_slots = unique_slots[active]
            act_mass = slot_mass[active]
            self.last_ot_active_slots.fill_(float(act_slots.numel()))

            if self.apply_centroid_refinement:
                keep = torch.pow(
                    torch.tensor(self.refinement_momentum, device=device, dtype=torch.float32),
                    act_mass,
                ).unsqueeze(1)
                self._ema_refine_bank(self.queue, act_slots, slot_weighted_sum[active], keep)
                if use_pre_queue and slot_weighted_route_sum is not None:
                    self._ema_refine_bank(self.routing_queue, act_slots, slot_weighted_route_sum[active], keep)

            # Record OT load & second-chance flags (OT-Load Clock protects hit slots;
            # Novelty-Protected Clock instead protects high-isolation insertions at write time).
            self.queue_usage[act_slots] += act_mass
            hit_slots = act_slots[act_mass >= self.clock_hit_threshold]
            if hit_slots.numel() > 0:
                self.queue_last_hit_age[hit_slots] = self.queue_age[hit_slots]
                if self.eviction_mode == "clock":
                    self.queue_second_chance[hit_slots] = 1.0
        else:
            self.last_ot_active_slots.zero_()

        # 2. Insertion mask (elastic: queries routed to dustbin get inserted)
        insert_mask = q_dustbin > 0.5
        refined_mask = ~insert_mask
        self.last_batch_refinement_mask = refined_mask.to(torch.uint8)
        self.last_count_refined.fill_(float(refined_mask.sum().item()))
        self.last_mean_insertion_prob.fill_(float(q_dustbin.mean().item()))

        # 3. Slow scalar Dustbin Potential adaptation tracking the actual discrete
        # refinement fraction (q_dustbin <= 0.5) so tau_ins converges to the
        # (1 - refinement_ratio)-quantile of effective similarities (<= 1.0) and
        # never drifts > 1.0 into a degenerate 0/B FIFO regime as embeddings sharpen.
        if self.adapt_dustbin:
            observed_refine_rate = refined_mask.float().mean()
            delta = self.dustbin_adapt_rate * (observed_refine_rate - self.refinement_ratio)
            self.dustbin_threshold.add_(delta)

        final_insert_mask = (
            insert_mask if self.skip_refined_insertion else torch.ones(B, dtype=torch.bool, device=device)
        )
        if self.eviction_mode == "novelty_clock" and final_insert_mask.any():
            ins_max_sim = max_sim[final_insert_mask]
            # Scale-invariant median isolation split: the 50% most isolated / novel insertions
            # receive second-chance protection (surviving 2 clock sweeps vs. 1 for redundant ones).
            median_sim = torch.median(ins_max_sim)
            self._last_insert_second_chance = (ins_max_sim <= median_sim).float()
        else:
            self._last_insert_second_chance = None

        return final_insert_mask

    @torch.no_grad()
    def _route_and_refine_heuristic_aiad(self, teacher_embeds: torch.Tensor) -> torch.Tensor:
        """Ablation baseline: full-bank 1-NN per-slot AIAD thresholding + centroid refinement."""
        Z = teacher_embeds.detach().float()
        B, D = Z.shape
        device = Z.device
        sims_full = torch.matmul(Z, self.queue.float())  # [B, K]
        best_sims, best_slots = sims_full.max(dim=1)

        hit_mask = best_sims > self.slot_thresholds[best_slots]
        refined_mask = hit_mask
        insert_mask = ~refined_mask

        if hit_mask.any():
            hit_slots = best_slots[hit_mask]
            hit_Z = Z[hit_mask]
            unique_slots, inv = torch.unique(hit_slots, return_inverse=True)
            U = unique_slots.numel()
            counts = torch.bincount(inv, minlength=U).float()

            if self.apply_centroid_refinement:
                slot_sum = torch.zeros((U, D), device=device, dtype=torch.float32)
                slot_sum.index_add_(0, inv, hit_Z)
                centroids = F.normalize(slot_sum, dim=1, eps=1e-8)
                old_protos = self.queue[:, unique_slots].float().T
                keep = torch.pow(
                    torch.tensor(self.refinement_momentum, device=device, dtype=torch.float32),
                    counts,
                ).unsqueeze(1)
                updated = F.normalize(keep * old_protos + (1.0 - keep) * centroids, dim=1, eps=1e-8)
                self.queue[:, unique_slots] = updated.T.to(self.queue.dtype)

            self.queue_usage[unique_slots] += counts
            self.queue_last_hit_age[unique_slots] = self.queue_age[unique_slots]
            if self.eviction_mode == "clock":
                self.queue_second_chance[unique_slots] = 1.0
            self.last_ot_active_slots.fill_(float(U))

            if self.refinement_update:
                eps = self.threshold_decay_rate
                rho = max(self.refinement_ratio, 1e-4)
                inc = eps * (1.0 - rho) / rho
                self.slot_thresholds.sub_(eps)
                self.slot_thresholds[unique_slots] += eps + inc
                self.slot_thresholds.clamp_(self.threshold_min, self.threshold_max)
        else:
            self.last_ot_active_slots.zero_()
            if self.refinement_update:
                self.slot_thresholds.sub_(self.threshold_decay_rate).clamp_(
                    self.threshold_min, self.threshold_max
                )

        self.last_batch_refinement_mask = refined_mask.to(torch.uint8)
        self.last_count_refined.fill_(float(refined_mask.sum().item()))
        self.last_mean_insertion_prob.fill_(float(insert_mask.float().mean().item()))

        if not self.skip_refined_insertion:
            return torch.ones(B, dtype=torch.bool, device=device)
        return insert_mask

    @torch.no_grad()
    def _route_and_refine(
        self,
        teacher_embeds: torch.Tensor,
        routing_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Dispatches routing mode and returns boolean insertion mask of shape [B]."""
        B = teacher_embeds.shape[0]
        device = teacher_embeds.device
        self._last_insert_second_chance = None

        if self.routing_mode == "fifo" or self.refinement_ratio <= 0.0:
            self.last_batch_refinement_mask = torch.zeros(B, dtype=torch.uint8, device=device)
            self.last_count_refined.zero_()
            self.last_ot_active_slots.zero_()
            self.last_mean_insertion_prob.fill_(1.0)
            return torch.ones(B, dtype=torch.bool, device=device)

        if self.routing_mode == "dustbin_uot":
            return self._route_and_refine_dustbin_uot(teacher_embeds, routing_embeds=routing_embeds)

        return self._route_and_refine_heuristic_aiad(teacher_embeds)

    @torch.no_grad()
    def update_queue(
        self,
        keys: torch.Tensor,
        labels: torch.Tensor | None = None,
        routing_keys: torch.Tensor | None = None,
        init_second_chance: torch.Tensor | None = None,
    ):
        """
        Inserts novel keys into the memory bank using O(1) Clock / Novelty-Clock Eviction
        with a Staleness Cap (`max_age`), or pure FIFO when `eviction_mode == "fifo"`.
        """
        device = keys.device
        M = keys.shape[0]
        if M == 0:
            self.last_count_inserted.zero_()
            self.last_actual_fifo_batch_size.zero_()
            self.last_second_chances_granted.zero_()
            self.last_staleness_evictions.zero_()
            self.queue_usage.mul_(self.usage_decay)
            self.queue_age += 1.0
            return

        if M > self.K:
            keys = keys[-self.K :]
            if labels is not None:
                labels = labels[-self.K :]
            if routing_keys is not None:
                routing_keys = routing_keys[-self.K :]
            if init_second_chance is not None:
                init_second_chance = init_second_chance[-self.K :]
            M = self.K

        ptr = int(self.queue_ptr.item()) % self.K
        second_chances_granted = 0
        staleness_evictions = 0

        if self.eviction_mode == "fifo" or self.routing_mode == "fifo" or self.refinement_ratio <= 0.0:
            victims = (torch.arange(M, device=device) + ptr) % self.K
            new_ptr = (ptr + M) % self.K
        else:
            collected = []
            already_picked = torch.zeros(self.K, dtype=torch.bool, device=device)
            needed = M
            cur = ptr
            scanned_total = 0
            max_scan = 2 * self.K

            while needed > 0 and scanned_total < max_scan:
                win = min(max(needed * 2, 256), self.K, max_scan - scanned_total)
                cand = (torch.arange(win, device=device) + cur) % self.K

                has_sc = self.queue_second_chance[cand] > 0.5
                is_expired = self.queue_age[cand] >= self.max_age
                protected = has_sc & (~is_expired)
                evictable = (~protected) & (~already_picked[cand])

                evict_pos = torch.nonzero(evictable, as_tuple=False).squeeze(-1)
                if evict_pos.numel() >= needed:
                    last_pos = int(evict_pos[needed - 1].item())
                    prefix_cand = cand[: last_pos + 1]
                    prefix_prot = protected[: last_pos + 1]
                    prefix_evict = evictable[: last_pos + 1]
                    prefix_exp_sc = (has_sc & is_expired & (~already_picked[cand]))[: last_pos + 1]

                    prot_slots = prefix_cand[prefix_prot]
                    if prot_slots.numel() > 0:
                        self.queue_second_chance[prot_slots] = 0.0
                        second_chances_granted += prot_slots.numel()

                    staleness_evictions += int(prefix_exp_sc.sum().item())
                    picked = prefix_cand[prefix_evict]
                    already_picked[picked] = True
                    collected.append(picked)
                    cur = (cur + last_pos + 1) % self.K
                    needed = 0
                else:
                    prot_slots = cand[protected]
                    if prot_slots.numel() > 0:
                        self.queue_second_chance[prot_slots] = 0.0
                        second_chances_granted += prot_slots.numel()
                    staleness_evictions += int((has_sc & is_expired & (~already_picked[cand])).sum().item())
                    if evict_pos.numel() > 0:
                        picked = cand[evict_pos]
                        already_picked[picked] = True
                        collected.append(picked)
                        needed -= picked.numel()
                    cur = (cur + win) % self.K
                    scanned_total += win

            victims = torch.cat(collected, dim=0)[:M]
            new_ptr = cur

        self.queue_ptr.fill_(float(new_ptr))

        # Write inserted prototypes & reset per-slot lifecycle metadata
        self.queue[:, victims] = F.normalize(keys.detach().float(), dim=1, eps=1e-8).T.to(self.queue.dtype)
        if self.routing_queue is not None and routing_keys is not None:
            self.routing_queue[:, victims] = F.normalize(routing_keys.detach().float(), dim=1, eps=1e-8).T.to(
                self.routing_queue.dtype
            )
        if labels is not None:
            self.queue_label[victims] = labels.detach().to(device=self.queue_label.device, dtype=self.queue_label.dtype)

        self.queue_age[victims] = 0.0
        self.queue_usage[victims] = 0.0
        self.queue_last_hit_age[victims] = 0.0
        if init_second_chance is not None:
            self.queue_second_chance[victims] = init_second_chance.detach().to(
                device=self.queue_second_chance.device, dtype=self.queue_second_chance.dtype
            )
        else:
            self.queue_second_chance[victims] = 0.0
        self.slot_thresholds[victims] = float(self.threshold_initial)

        # Global temporal tick
        self.queue_usage.mul_(self.usage_decay)
        self.queue_age += 1.0

        self.last_count_inserted.fill_(float(M))
        self.last_actual_fifo_batch_size.fill_(float(M))
        self.last_second_chances_granted.fill_(float(second_chances_granted))
        self.last_staleness_evictions.fill_(float(staleness_evictions))

    @torch.no_grad()
    def _broadcast_memory_state(self, include_labels: bool = True):
        if not dist.is_initialized():
            return
        dist.barrier()
        buffers = [
            self.queue,
            self.queue_ptr,
            self.queue_usage,
            self.queue_age,
            self.queue_last_hit_age,
            self.queue_second_chance,
            self.dustbin_threshold,
            self.slot_thresholds,
        ]
        if self.routing_queue is not None:
            buffers.append(self.routing_queue)
        if include_labels:
            buffers.append(self.queue_label)
        if dist.get_rank() == 0:
            for tensor in buffers:
                if not tensor.is_contiguous():
                    tensor.set_(tensor.contiguous())
        for tensor in buffers:
            dist.broadcast(tensor, src=0)

    def _run_partitioned_loss_tasks(
        self,
        memory_embeds: torch.Tensor,
        student_embeds: torch.Tensor,
        teacher_embeds: torch.Tensor,
        student_embeds_shape,
        teacher_embeds_shape,
        teacher_temp: float,
        student_logit_scale: torch.Tensor | None = None,
        teacher_logit_scale: torch.Tensor | None = None,
    ):
        """Runs the anti-collapse Partitioned Sinkhorn-Knopp Loss tasks (with optional scalar logit scale)."""
        student_partition_probs_list, teacher_partition_probs_list = [], []
        bs = teacher_embeds.shape[0]
        s_scale = student_logit_scale
        t_scale = teacher_logit_scale.detach() if teacher_logit_scale is not None else None

        for _ in range(self.num_tasks):
            anchor_indices, memory_block_indices = self.get_partition_and_memory_indices()
            memory_block_indices = memory_block_indices[:4096]

            anchor_embeds = torch.take_along_dim(
                memory_embeds, indices=anchor_indices.unsqueeze(0), dim=1
            )

            student_logits = student_embeds @ anchor_embeds
            if s_scale is not None:
                student_logits = student_logits * s_scale

            if self.teacher_target_norm == "sinkhorn_knopp":
                candidate_support_embeds = torch.take_along_dim(
                    memory_embeds, indices=memory_block_indices.unsqueeze(0), dim=1
                )
                teacher_logits_local = (
                    torch.cat((candidate_support_embeds.t(), teacher_embeds), dim=0) @ anchor_embeds
                )
                if t_scale is not None:
                    teacher_logits_local = teacher_logits_local * t_scale
                teacher_probs = self.sinkhorn_knopp_teacher(teacher_logits_local, teacher_temp)[-bs:, :]
            else:
                teacher_logits_local = teacher_embeds @ anchor_embeds
                if t_scale is not None:
                    teacher_logits_local = teacher_logits_local * t_scale
                teacher_probs = F.softmax(teacher_logits_local.float() / teacher_temp, dim=-1)

            if len(student_embeds_shape) == 3:
                student_logits = student_logits.view(student_embeds_shape[0], student_embeds_shape[1], -1)
            if len(teacher_embeds_shape) == 3:
                teacher_probs = teacher_probs.view(teacher_embeds_shape[0], teacher_embeds_shape[1], -1)

            student_partition_probs_list.append(student_logits)
            teacher_partition_probs_list.append(teacher_probs)

        return student_partition_probs_list, teacher_partition_probs_list

    def forward_global(
        self,
        student_embeds,
        teacher_embeds,
        student_temp,
        teacher_temp,
        update_memory=False,
        true_labels=None,
        teacher_routing_embeds=None,
        student_logit_scale=None,
        teacher_logit_scale=None,
    ):
        del student_temp  # Applied inside CAMLoss
        memory_embeds = self.get_features()

        local_view_for_memory = teacher_embeds[1].detach()
        local_routing_for_memory = (
            F.normalize(teacher_routing_embeds[1].detach().float(), dim=-1, eps=1e-8)
            if (self.routing_space == "pre_head" and teacher_routing_embeds is not None)
            else None
        )
        student_embeds_shape = student_embeds.shape
        teacher_embeds_shape = teacher_embeds.shape

        if len(student_embeds_shape) == 3:
            student_embeds = student_embeds.view(-1, student_embeds_shape[-1])
        if len(teacher_embeds_shape) == 3:
            teacher_embeds = teacher_embeds.view(-1, teacher_embeds_shape[-1])

        # 1. Partitioned Sinkhorn-Knopp Loss (preserved unchanged for anti-collapse)
        student_list, teacher_list = self._run_partitioned_loss_tasks(
            memory_embeds=memory_embeds,
            student_embeds=student_embeds,
            teacher_embeds=teacher_embeds,
            student_embeds_shape=student_embeds_shape,
            teacher_embeds_shape=teacher_embeds_shape,
            teacher_temp=teacher_temp,
            student_logit_scale=student_logit_scale,
            teacher_logit_scale=teacher_logit_scale,
        )

        # 2. Full-Bank Dustbin UOT Routing & Clock Eviction (Rank 0 only, no_grad)
        if update_memory:
            local_labels_for_memory = true_labels
            local_quota = max(1, self.target_update_size // self.world_size)
            if local_view_for_memory.shape[0] > local_quota:
                indices = torch.randperm(local_view_for_memory.shape[0], device=teacher_embeds.device)[:local_quota]
                local_view_for_memory = local_view_for_memory[indices]
                if local_labels_for_memory is not None:
                    local_labels_for_memory = local_labels_for_memory[indices]
                if local_routing_for_memory is not None:
                    local_routing_for_memory = local_routing_for_memory[indices]

            if dist.is_initialized():
                global_teacher_embeds = self.concat_all_gather(local_view_for_memory)
                global_labels = (
                    self.concat_all_gather(local_labels_for_memory)
                    if local_labels_for_memory is not None
                    else None
                )
                global_routing_embeds = (
                    self.concat_all_gather(local_routing_for_memory)
                    if local_routing_for_memory is not None
                    else None
                )
            else:
                global_teacher_embeds = local_view_for_memory
                global_labels = local_labels_for_memory
                global_routing_embeds = local_routing_for_memory

            if self.K > 0 and global_teacher_embeds.shape[0] > 0:
                self.usage_decay = math.pow(self.target_residual, global_teacher_embeds.shape[0] / self.K)

            if not dist.is_initialized() or dist.get_rank() == 0:
                insert_mask = self._route_and_refine(
                    global_teacher_embeds, routing_embeds=global_routing_embeds
                )
                keys_to_insert = global_teacher_embeds[insert_mask]
                labels_to_insert = global_labels[insert_mask] if global_labels is not None else None
                routing_to_insert = (
                    global_routing_embeds[insert_mask] if global_routing_embeds is not None else None
                )
                self.update_queue(
                    keys_to_insert,
                    labels=labels_to_insert,
                    routing_keys=routing_to_insert,
                    init_second_chance=self._last_insert_second_chance,
                )

            self._broadcast_memory_state(include_labels=True)

        return student_list, teacher_list

    def forward_local(
        self,
        student_embeds,
        teacher_embeds,
        student_temp,
        teacher_temp,
        student_logit_scale=None,
        teacher_logit_scale=None,
    ):
        del student_temp  # Applied inside iBOTPatchLoss
        memory_embeds = self.get_features()

        student_embeds_shape = student_embeds.shape
        teacher_embeds_shape = teacher_embeds.shape

        if len(student_embeds_shape) == 3:
            student_embeds = student_embeds.view(-1, student_embeds_shape[-1])
        if len(teacher_embeds_shape) == 3:
            teacher_embeds = teacher_embeds.view(-1, teacher_embeds_shape[-1])

        # 1. Partitioned Sinkhorn-Knopp Loss (preserved unchanged for anti-collapse)
        student_list, teacher_list = self._run_partitioned_loss_tasks(
            memory_embeds=memory_embeds,
            student_embeds=student_embeds,
            teacher_embeds=teacher_embeds,
            student_embeds_shape=student_embeds_shape,
            teacher_embeds_shape=teacher_embeds_shape,
            teacher_temp=teacher_temp,
            student_logit_scale=student_logit_scale,
            teacher_logit_scale=teacher_logit_scale,
        )

        # 2. Full-Bank Dustbin UOT Routing & Clock Eviction (Rank 0 only, no_grad)
        local_quota = max(1, self.target_update_size // self.world_size)
        local_teacher_view = teacher_embeds.detach()
        if local_teacher_view.shape[0] > local_quota:
            indices = torch.randperm(local_teacher_view.shape[0], device=teacher_embeds.device)[:local_quota]
            local_teacher_view = local_teacher_view[indices]

        if dist.is_initialized():
            global_teacher_embeds = self.concat_all_gather(local_teacher_view)
        else:
            global_teacher_embeds = local_teacher_view

        if self.K > 0 and global_teacher_embeds.shape[0] > 0:
            self.usage_decay = math.pow(self.target_residual, global_teacher_embeds.shape[0] / self.K)

        if not dist.is_initialized() or dist.get_rank() == 0:
            insert_mask = self._route_and_refine(global_teacher_embeds)
            keys_to_insert = global_teacher_embeds[insert_mask]
            self.update_queue(keys_to_insert, labels=None, init_second_chance=self._last_insert_second_chance)

        self._broadcast_memory_state(include_labels=False)

        return student_list, teacher_list

    def forward(self):
        raise NotImplementedError

    @torch.no_grad()
    def show_memory_healthy_report(self):
        if dist.is_initialized() and dist.get_rank() != 0:
            return
        stats = self.report_statistics()
        refined = int(stats["last_count_refined"])
        inserted = int(stats["last_count_inserted"])
        sc_granted = int(stats["last_second_chances_granted"])
        stale_evict = int(stats["last_staleness_evictions"])
        report = (
            f"\n=====================================================\n"
            f"  CAM MEMORY REPORT (K={self.K}, {self.routing_mode}/{self.routing_space}/{self.eviction_mode})\n"
            f"=====================================================\n"
            f"  Refined / Inserted : {refined:4d} / {inserted:4d} (Target Update: {self.target_update_size})\n"
            f"  Dustbin tau_ins    : {stats['dustbin_threshold']:.4f} | Mean q_dustbin: {stats['last_mean_insertion_prob']:.3f}\n"
            f"  Active OT Slots    : {int(stats['last_ot_active_slots'])} | 2nd-Chance Pool: {stats['second_chance_active_pct']:.1f}%\n"
            f"  Clock Saved / Cap  : {sc_granted:4d} saved | {stale_evict:4d} hit Staleness Cap ({self.max_age:.0f})\n"
            f"  Age Mean / Q95 /Max: {stats['age_mean']:.1f} / {stats['age_q95']:.1f} / {stats['age_max']:.0f}\n"
            f"  Usage Entropy      : {stats['metric_usage_entropy']:.4f} | Dead Slots: {stats['health_dead_slots_total_pct']:.1f}%\n"
            f"=====================================================\n"
        )
        print(report)
