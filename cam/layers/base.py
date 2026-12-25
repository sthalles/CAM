# base.py
import math
from abc import ABC, abstractmethod

import torch
import torch.distributed as dist
from torch import nn


class BaseMemory(nn.Module, ABC):
    """
    Abstract base class for Complexity-Adaptive Memory (CAM) banks.

    Manages:
    - Core memory buffers (prototypes, ring pointer, age, OT usage, second-chance bits,
      scalar dustbin potential, and legacy per-slot thresholds for ablation compatibility)
    - Distributed helpers (concat_all_gather, partitioned Sinkhorn-Knopp teacher targets)
    - Random multi-task partitioning (retained for anti-collapse DINO/iBOT losses)
    - Queue health & complexity diagnostics
    """

    def __init__(
        self,
        K,
        partition_size,
        out_dim=256,
        num_tasks=1,
        threshold_initial=0.5,
        routing_space="post_head",
        routing_dim=None,
    ):
        super().__init__()
        self.K = K
        self.partition_size = partition_size
        self.out_dim = out_dim
        self.num_tasks = num_tasks
        self.threshold_initial = threshold_initial
        self.routing_space = str(routing_space)
        self.routing_dim = int(routing_dim) if routing_dim is not None else int(out_dim)

    def init_weights(self):
        """
        Initializes (or resets) all buffers.

        NOTE: Counters and pointers use dtype=torch.float because train.py fills all
        floating-point tensors with NaN before calling init_weights() to catch
        uninitialized state.
        """
        # --- Core Memory Buffers ---
        queue = torch.randn(self.out_dim, self.K)
        self.register_buffer("queue", nn.functional.normalize(queue, dim=0))
        if self.routing_space == "pre_head":
            routing_queue = torch.randn(self.routing_dim, self.K)
            self.register_buffer("routing_queue", nn.functional.normalize(routing_queue, dim=0))
        else:
            self.routing_queue = None

        self.register_buffer("queue_ptr", torch.zeros(1, dtype=torch.float))
        self.register_buffer("queue_age", torch.zeros(self.K, dtype=torch.float))
        self.register_buffer("queue_usage", torch.zeros(self.K, dtype=torch.float))
        self.register_buffer("queue_last_hit_age", torch.zeros(self.K, dtype=torch.float))
        self.register_buffer("queue_second_chance", torch.zeros(self.K, dtype=torch.float))
        self.register_buffer("queue_label", torch.full((self.K,), -1.0, dtype=torch.float))

        # Scalar Dustbin Potential tau_ins (used by Dustbin UOT)
        self.register_buffer(
            "dustbin_threshold",
            torch.tensor(float(self.threshold_initial), dtype=torch.float),
        )
        # Per-slot thresholds (used only when running the heuristic_aiad ablation)
        self.register_buffer(
            "slot_thresholds",
            torch.full((self.K,), float(self.threshold_initial), dtype=torch.float),
        )

        # --- Reporting Buffers ---
        self.register_buffer("last_count_refined", torch.tensor(0.0, dtype=torch.float))
        self.register_buffer("last_count_inserted", torch.tensor(0.0, dtype=torch.float))
        self.register_buffer("last_second_chances_granted", torch.tensor(0.0, dtype=torch.float))
        self.register_buffer("last_staleness_evictions", torch.tensor(0.0, dtype=torch.float))
        self.register_buffer("last_mean_insertion_prob", torch.tensor(1.0, dtype=torch.float))
        self.register_buffer("last_ot_active_slots", torch.tensor(0.0, dtype=torch.float))
        self.register_buffer("last_actual_fifo_batch_size", torch.tensor(0.0, dtype=torch.float))

        self.register_buffer(
            "last_batch_refinement_mask",
            torch.zeros(1, dtype=torch.uint8),
            persistent=False,
        )

        # --- Running Geometry Diagnostics ---
        self.register_buffer("running_isolation_sum", torch.tensor(0.0, dtype=torch.float))
        self.register_buffer("running_isolation_count", torch.tensor(1e-6, dtype=torch.float))
        self.register_buffer("last_reported_isolation", torch.tensor(0.0, dtype=torch.float))
        self.register_buffer("running_rank_sum", torch.tensor(0.0, dtype=torch.float))
        self.register_buffer("running_rank_count", torch.tensor(1e-6, dtype=torch.float))

    @property
    def ptr_idx(self):
        return self.queue_ptr.long()

    @property
    def age_idx(self):
        return self.queue_age.long()

    @property
    def label_idx(self):
        return self.queue_label.long()

    def get_features(self):
        return self.queue.clone().detach()

    def get_ages(self):
        return self.queue_age.clone().detach()

    def get_usage(self):
        return self.queue_usage.clone().detach()

    def get_last_hit_ages(self):
        return self.queue_last_hit_age.clone().detach()

    def __str__(self):
        return (
            f"{self.__class__.__name__}("
            f"K={self.K}, "
            f"partition_size={self.partition_size}, "
            f"out_dim={self.out_dim})"
        )

    @torch.no_grad()
    def compute_effective_rank(self, anchor_embeds):
        singular_values = torch.linalg.svdvals(anchor_embeds.float())
        singular_values = singular_values + 1e-10
        p = singular_values / singular_values.sum()
        entropy = -torch.sum(p * torch.log(p))
        effective_rank = torch.exp(entropy)
        max_possible_rank = min(anchor_embeds.shape)
        return (effective_rank / max_possible_rank).item()

    @torch.no_grad()
    def compute_usage_entropy(self):
        probs = self.queue_usage.float() + 1e-6
        probs = probs / probs.sum()
        entropy = -torch.sum(probs * torch.log(probs))
        max_entropy = math.log(max(self.K, 2))
        return (entropy / max_entropy).item()

    @torch.no_grad()
    def measure_partition_isolation(self, anchor_embeds):
        prototypes = anchor_embeds.float().T
        sim_matrix = torch.matmul(prototypes, prototypes.T)
        sim_matrix.fill_diagonal_(-1.0)
        max_sim, _ = sim_matrix.max(dim=1)
        isolation = torch.clamp(1.0 - max_sim, min=0.0)
        self.running_isolation_sum += isolation.mean()
        self.running_isolation_count += 1.0

    @staticmethod
    @torch.no_grad()
    def concat_all_gather(tensor):
        if not dist.is_initialized():
            return tensor
        tensors_gather = [
            torch.ones_like(tensor) for _ in range(dist.get_world_size())
        ]
        dist.all_gather(tensors_gather, tensor, async_op=False)
        return torch.cat(tensors_gather, dim=0)

    def get_partition_and_memory_indices(self):
        """Randomly partitions memory indices for the Partitioned Sinkhorn-Knopp Loss."""
        device = self.queue.device
        rand_cluster_indices = torch.randperm(self.K, device=device)
        partition, memory_block_indices = torch.split(
            rand_cluster_indices,
            split_size_or_sections=(self.partition_size, self.K - self.partition_size),
        )
        return partition, memory_block_indices

    @torch.no_grad()
    def sinkhorn_knopp_teacher(self, teacher_output, teacher_temp, n_iterations=3):
        """Standard balanced Sinkhorn-Knopp for Partitioned Sinkhorn-Knopp Loss targets."""
        teacher_output = teacher_output.float()
        world_size = dist.get_world_size() if dist.is_initialized() else 1
        Q = torch.exp(teacher_output / teacher_temp).t()
        B = Q.shape[1] * world_size
        K = Q.shape[0]

        sum_Q = torch.sum(Q)
        if dist.is_initialized():
            dist.all_reduce(sum_Q)
        Q /= sum_Q

        for _ in range(n_iterations):
            sum_of_rows = torch.sum(Q, dim=1, keepdim=True)
            if dist.is_initialized():
                dist.all_reduce(sum_of_rows)
            Q /= sum_of_rows
            Q /= K

            Q /= torch.sum(Q, dim=0, keepdim=True)
            Q /= B

        Q *= B
        return Q.t()

    @abstractmethod
    @torch.no_grad()
    def update_queue(self, keys, labels=None):
        raise NotImplementedError

    @abstractmethod
    def forward(self, *args, **kwargs):
        raise NotImplementedError

    @torch.no_grad()
    def report_statistics(self):
        age = self.queue_age.float()
        usage = self.queue_usage.float()
        last_hit_age = self.queue_last_hit_age.float()
        last_hit_ages = age - last_hit_age

        age_mean = age.mean().item()
        age_max = age.max().item()
        age_std = age.std().item() if age.numel() > 1 else 0.0
        age_q95 = torch.quantile(age, 0.95).item() if age.numel() > 0 else 0.0

        usage_mean = usage.mean().item()
        if self.running_isolation_count > 0.001:
            avg_isolation = (self.running_isolation_sum / self.running_isolation_count).item()
            self.last_reported_isolation.fill_(avg_isolation)
            self.running_isolation_sum.fill_(0.0)
            self.running_isolation_count.fill_(1e-6)
        else:
            avg_isolation = self.last_reported_isolation.item()

        staleness_scores = last_hit_ages / (torch.log(usage + 1.0) + 1.0)
        death_threshold = 0.1
        zero_usage_pct = ((usage < death_threshold).sum().item() / self.K) * 100.0
        age_q75 = torch.quantile(age, 0.75).item() if age.max().item() > 0 else 0.0
        dead_slots_pct = (((age >= age_q75) & (usage < death_threshold)).sum().item() / self.K) * 100.0

        usage_entropy = self.compute_usage_entropy()
        avg_rank = (
            (self.running_rank_sum / self.running_rank_count).item()
            if self.running_rank_count > 0.001
            else 0.0
        )

        return {
            "age_mean": age_mean,
            "age_max": age_max,
            "age_std": age_std,
            "age_q95": age_q95,
            "usage_mean": usage_mean,
            "usage_median": usage.median().item(),
            "usage_max": usage.max().item(),
            "usage_std": usage.std().item() if usage.numel() > 1 else 0.0,
            "dustbin_threshold": self.dustbin_threshold.item(),
            "second_chance_active_pct": (self.queue_second_chance.float().mean().item()) * 100.0,
            "staleness_mean": staleness_scores.mean().item(),
            "staleness_95th_percentile": torch.quantile(staleness_scores, 0.95).item(),
            "staleness_max": staleness_scores.max().item(),
            "last_count_refined": self.last_count_refined.item(),
            "last_count_inserted": self.last_count_inserted.item(),
            "last_second_chances_granted": self.last_second_chances_granted.item(),
            "last_staleness_evictions": self.last_staleness_evictions.item(),
            "last_mean_insertion_prob": self.last_mean_insertion_prob.item(),
            "last_ot_active_slots": self.last_ot_active_slots.item(),
            "health_zero_usage_slots_pct": zero_usage_pct,
            "health_dead_slots_total_pct": dead_slots_pct,
            "isolation_mean": avg_isolation,
            "metric_usage_entropy": usage_entropy,
            "metric_effective_rank": avg_rank,
        }

    @abstractmethod
    @torch.no_grad()
    def show_memory_healthy_report(self):
        raise NotImplementedError
