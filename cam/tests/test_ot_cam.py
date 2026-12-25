"""Unit tests for Complexity-Adaptive Memory (OT-CAM): Dustbin UOT & OT-Load Clock Eviction."""

import math
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from cam.layers.cam_head import CAMHead, ParametricDINOHead
from cam.layers.memory import Memory
from cam.train.param_groups import get_params_groups_with_decay_fsdp


def _make_memory(**overrides) -> Memory:
    defaults = {
        "K": 256,
        "partition_size": 64,
        "out_dim": 32,
        "num_tasks": 4,
        "threshold_initial": 0.75,
        "routing_mode": "dustbin_uot",
        "eviction_mode": "clock",
        "refinement_ratio": 0.30,
        "refinement_momentum": 0.90,
        "target_update_size": 32,
        "ot_eps": 0.05,
        "ot_reg_m": 0.5,
        "ot_iters": 5,
        "ot_topk": 16,
        "ot_slot_capacity": 4.0,
        "max_age_multiplier": 4.0,
        "clock_hit_threshold": 0.25,
    }
    defaults.update(overrides)
    mem = Memory(**defaults)
    mem.init_weights()
    return mem


def test_nan_meta_init_clean():
    """Simulates train.py filling all float buffers with NaN before init_weights()."""
    mem = _make_memory()
    mem._apply(
        lambda t: torch.full_like(
            t,
            fill_value=math.nan if t.dtype.is_floating_point else (2 ** (t.dtype.itemsize * 8 - 1) - 1),
        ),
        recurse=True,
    )
    mem.init_weights()
    for name, buf in mem.named_buffers():
        if buf.dtype.is_floating_point:
            assert not torch.isnan(buf).any(), f"Buffer {name} still contains NaN after init_weights()"


def test_dustbin_uot_anti_black_hole_capacity():
    """Verify upper-capacity dual potentials cap slot load even when 32 clones hit 1 prototype."""
    torch.manual_seed(0)
    mem = _make_memory(K=128, out_dim=32, ot_slot_capacity=4.0, ot_reg_m=0.0, ot_iters=10, threshold_initial=0.70)
    # Place one orthogonal anchor at slot 0; make all other slots orthogonal in subspace
    anchor = torch.zeros(32)
    anchor[0] = 1.0
    other = torch.randn(32, 127)
    other[0, :] = 0.0
    other = F.normalize(other, dim=0)
    mem.queue[:, 0] = anchor
    mem.queue[:, 1:] = other

    # 32 identical copies of anchor query slot 0
    clones = anchor.unsqueeze(0).repeat(32, 1)
    unique_slots, slot_mass, _, q_dustbin = mem.solve_dustbin_uot(clones)

    slot0_pos = (unique_slots == 0).nonzero(as_tuple=False)
    assert slot0_pos.numel() == 1
    mass_slot0 = slot_mass[slot0_pos.item()].item()
    # Hard inequality projection (ot_reg_m=0.0 -> gamma=1.0) must enforce w_0 <= c_max (with tiny tol)
    assert mass_slot0 <= 4.15, f"Slot 0 absorbed {mass_slot0:.2f} > capacity 4.0 (black hole!)"
    assert q_dustbin.min().item() >= 0.0 and q_dustbin.max().item() <= 1.0


def test_dustbin_uot_complexity_adaptive_elastic_routing():
    """Redundant head cluster refines elastically (>15%!); novel tail vectors route to dustbin."""
    torch.manual_seed(42)
    mem = _make_memory(
        K=128,
        out_dim=64,
        threshold_initial=0.70,
        ot_slot_capacity=8.0,
        ot_eps=0.03,
        ot_iters=6,
        adapt_dustbin=False,
    )
    # Seed 8 distinct orthonormal head prototypes in slots 0..7, noise in 8..127 (orthogonal to dims 0..15)
    head_protos = torch.eye(64)[:8]  # [8, 64]
    mem.queue[:, :8] = head_protos.T
    bg = torch.randn(64, 120)
    bg[:16, :] = 0.0
    mem.queue[:, 8:] = F.normalize(bg, dim=0)

    # Batch of 40 queries: 32 redundant views near head_protos (80%!), 8 novel orthogonal tail views (dims 8..15)
    head_queries = []
    for c in range(8):
        noise = torch.randn(4, 64) * 0.05
        q = F.normalize(head_protos[c].unsqueeze(0) + noise, dim=1)
        head_queries.append(q)
    head_queries = torch.cat(head_queries, dim=0)  # [32, 64]
    tail_queries = torch.eye(64)[8:16]  # [8, 64] orthogonal to entire memory!
    batch = torch.cat([head_queries, tail_queries], dim=0)

    _, _, _, q_dustbin = mem.solve_dustbin_uot(batch)
    # Head views should refine (low insertion prob); tail views should insert (high insertion prob)
    assert q_dustbin[:32].mean().item() < 0.15, f"Expected head views to refine, got q_dustbin={q_dustbin[:32].mean():.3f}"
    assert q_dustbin[32:].mean().item() > 0.85, f"Expected tail views to insert, got q_dustbin={q_dustbin[32:].mean():.3f}"

    # Elastic compression must exceed the old hard 15% cap!
    insert_mask = mem._route_and_refine(batch)
    refined_frac = (~insert_mask).float().mean().item()
    assert refined_frac >= 0.70, f"Expected elastic refinement >= 70% on 80%-redundant batch, got {refined_frac:.2%}"


def test_transport_weighted_centroid_refinement():
    """Multiple queries hitting the same slot move the prototype toward their normalized centroid."""
    mem = _make_memory(K=32, out_dim=4, threshold_initial=0.50, refinement_momentum=0.5, adapt_dustbin=False)
    mem.queue.zero_()
    # Slot 0 = [1, 0, 0, 0]; all other slots = [-1, 0, 0, 0]
    mem.queue[:, 0] = torch.tensor([1.0, 0.0, 0.0, 0.0])
    mem.queue[:, 1:] = torch.tensor([-1.0, 0.0, 0.0, 0.0]).unsqueeze(1)

    # Two symmetric queries tilted along +y and -y (and both tilted along +z):
    # Their centroid has y=0, z>0! Last-write-wins would wrongly leave y!=0.
    q1 = F.normalize(torch.tensor([0.9, 0.3, 0.3, 0.0]), dim=0)
    q2 = F.normalize(torch.tensor([0.9, -0.3, 0.3, 0.0]), dim=0)
    batch = torch.stack([q1, q2], dim=0)

    mem._route_and_refine(batch)
    updated_proto = mem.queue[:, 0]
    assert abs(updated_proto.norm().item() - 1.0) < 1e-5
    assert abs(updated_proto[1].item()) < 1e-4, f"Expected symmetric y-cancellation in centroid, got y={updated_proto[1].item()}"
    assert updated_proto[2].item() > 0.05, f"Expected prototype to move toward +z centroid, got z={updated_proto[2].item()}"


def test_clock_eviction_second_chance_and_staleness_cap():
    """Active slots get a second chance; expired slots hit Staleness Cap and evict immediately."""
    mem = _make_memory(K=10, partition_size=4, out_dim=8, target_update_size=2, max_age_multiplier=2.0)
    # nominal_turnover = 5.0 -> max_age = 10.0
    mem.queue_ptr.fill_(0.0)
    mem.queue_age.fill_(2.0)
    mem.queue_second_chance.zero_()

    # Protect slot 0 (young, second_chance=1) and expire slot 1 (old >= max_age, second_chance=1)
    mem.queue_second_chance[0] = 1.0
    mem.queue_age[0] = 3.0
    mem.queue_second_chance[1] = 1.0
    mem.queue_age[1] = 12.0  # >= max_age=10.0 -> must evict!

    saved_proto_0 = mem.queue[:, 0].clone()
    new_keys = F.normalize(torch.randn(2, 8), dim=1)
    mem.update_queue(new_keys)

    # Slot 0 must survive with second_chance cleared; slots 1 and 2 must be evicted
    assert torch.allclose(mem.queue[:, 0], saved_proto_0), "Protected young slot 0 should survive via Clock second chance"
    assert mem.queue_second_chance[0].item() == 0.0, "Second-chance bit should be cleared after protection"
    assert mem.last_second_chances_granted.item() == 1.0
    assert mem.last_staleness_evictions.item() == 1.0
    assert mem.queue_age[1].item() == 1.0  # reset to 0 then ticked +1
    assert mem.queue_age[2].item() == 1.0
    assert int(mem.queue_ptr.item()) == 3


def test_clock_eviction_unique_victims_across_two_passes():
    """When nearly all slots are protected, Clock eviction wraps cleanly with unique victims."""
    mem = _make_memory(K=8, partition_size=4, out_dim=8, target_update_size=4, max_age_multiplier=4.0)
    mem.queue_second_chance.fill_(1.0)
    mem.queue_second_chance[0] = 0.0  # only slot 0 initially unprotected
    mem.queue_age.fill_(1.0)

    new_keys = F.normalize(torch.randn(6, 8), dim=1)
    mem.update_queue(new_keys)

    # Exactly 6 unique slots should have been reset (age == 1.0 after tick) while 2 kept age == 2.0
    reset_count = int((mem.queue_age == 1.0).sum().item())
    kept_count = int((mem.queue_age == 2.0).sum().item())
    assert reset_count == 6 and kept_count == 2, f"Expected 6 reset & 2 kept, got {reset_count} / {kept_count}"


def test_passive_fifo_baseline_and_forward_gradients():
    """Verify Passive FIFO mode and Partitioned Sinkhorn-Knopp Loss gradients end-to-end."""
    mem = _make_memory(K=64, partition_size=16, out_dim=16, num_tasks=4, routing_mode="fifo", refinement_ratio=0.0)
    student = F.normalize(torch.randn(2, 8, 16), dim=-1).requires_grad_(True)
    teacher = F.normalize(torch.randn(2, 8, 16), dim=-1)
    labels = torch.arange(8, dtype=torch.long)

    s_list, t_list = mem.forward_global(student, teacher, student_temp=0.1, teacher_temp=0.07, update_memory=True, true_labels=labels)
    assert len(s_list) == 4 and len(t_list) == 4
    assert s_list[0].shape == (2, 8, 16)
    assert t_list[0].shape == (2, 8, 16)
    assert torch.allclose(t_list[0].sum(dim=-1), torch.ones(2, 8), atol=1e-4)
    assert mem.last_count_refined.item() == 0.0
    assert mem.last_count_inserted.item() == 8.0

    # Gradient flow through Partitioned Sinkhorn-Knopp Loss
    loss = sum(-(t * F.log_softmax(s / 0.1, dim=-1)).sum(dim=-1).mean() for s, t in zip(s_list, t_list))
    loss.backward()
    assert student.grad is not None and not torch.isnan(student.grad).any()


def test_cam_head_no_dead_last_layer():
    """CAMHead must not instantiate dead 67M last_layer prototype weights."""
    head = CAMHead(in_dim=768, out_dim=65536, hidden_dim=2048, bottleneck_dim=256, nlayers=3)
    assert not hasattr(head, "last_layer"), "Dead last_layer should be removed from CAMHead"
    x = torch.randn(4, 768)
    out = head(x)
    assert out.shape == (4, 256)
    assert torch.allclose(out.norm(dim=-1), torch.ones(4), atol=1e-5)


def test_dustbin_uot_entropy_offset_prevents_late_training_saturation():
    """Dustbin +log(k_ot) prior keeps tau_ins calibrated and controllable under dense s~0.95 clusters."""
    torch.manual_seed(7)
    mem = _make_memory(
        K=256,
        out_dim=32,
        ot_eps=0.05,
        ot_topk=16,
        ot_slot_capacity=64.0,
        ot_reg_m=0.5,
        refinement_ratio=0.30,
        threshold_initial=0.80,
        threshold_max=1.05,
        adapt_dustbin=True,
    )
    # Build 8 tight clusters (32 slots each) mimicking late-training cosine similarities ~0.94..0.99
    centers = F.normalize(torch.randn(8, 32), dim=1)
    slots = []
    for c in range(8):
        noise = torch.randn(32, 32) * 0.04
        slots.append(F.normalize(centers[c].unsqueeze(0) + noise, dim=1))
    mem.queue.copy_(torch.cat(slots, dim=0).T)

    # 1. Analytical calibration: 16 identical clones at s=1.0 give q_dustbin > 0.5 at tau_ins=1.05
    mem.dustbin_threshold.fill_(1.05)
    clone_q = centers[0].unsqueeze(0)
    mem.queue[:, :16] = centers[0].unsqueeze(1)
    _, _, _, q_clone = mem.solve_dustbin_uot(clone_q)
    assert q_clone.item() > 0.5, f"Expected controllable dustbin (q > 0.5) at tau=1.05, got {q_clone.item():.3f}"

    # 2. Controller convergence on high-similarity batch (mix of tight s~0.98 and looser s~0.90 views)
    mem.dustbin_threshold.fill_(0.80)
    mem.queue.copy_(torch.cat(slots, dim=0).T)
    mem.dustbin_adapt_rate = 0.05  # accelerate convergence for fast unit test
    for _ in range(120):
        tight_c = centers[torch.randint(0, 8, (16,))]
        loose_c = centers[torch.randint(0, 8, (16,))]
        q_tight = F.normalize(tight_c + torch.randn_like(tight_c) * 0.03, dim=1)
        q_loose = F.normalize(loose_c + torch.randn_like(loose_c) * 0.12, dim=1)
        batch = torch.cat([q_tight, q_loose], dim=0)
        mem._route_and_refine_dustbin_uot(batch)

    tau_final = mem.dustbin_threshold.item()
    refine_frac = mem.last_count_refined.item() / 32.0
    assert 0.85 <= tau_final <= 1.05, f"Expected tau_ins to self-calibrate on cosine scale, got {tau_final:.4f}"
    assert 0.10 <= refine_frac <= 0.55, (
        f"Expected controlled refinement near 0.30, got {refine_frac:.2%} (tau={tau_final:.4f})"
    )


def test_dustbin_uot_quantile_adaptation_never_degenerates_to_zero_refinement():
    """Adapting tau_ins to discrete refined_mask prevents tau_ins > 1.0 and 0/B FIFO collapse."""
    torch.manual_seed(13)
    mem = _make_memory(
        K=256,
        out_dim=32,
        ot_eps=0.02,
        ot_topk=16,
        ot_slot_capacity=4.0,
        ot_reg_m=0.5,
        refinement_ratio=0.30,
        threshold_initial=0.80,
        adapt_dustbin=True,
    )
    # Tightly clustered late-training similarities (~0.95..0.995) that caused soft-mean control
    # to push tau_ins > 1.0 and collapse hard refinement (q_dustbin <= 0.5) to 0/B.
    centers = F.normalize(torch.randn(8, 32), dim=1)
    slots = [F.normalize(centers[c].unsqueeze(0) + torch.randn(32, 32) * 0.025, dim=1) for c in range(8)]
    mem.queue.copy_(torch.cat(slots, dim=0).T)
    mem.dustbin_adapt_rate = 0.04

    recent_fracs = []
    for step in range(200):
        idx = torch.randint(0, 8, (64,))
        noise_scale = torch.linspace(0.01, 0.05, 64).unsqueeze(1)
        batch = F.normalize(centers[idx] + torch.randn(64, 32) * noise_scale, dim=1)
        mem._route_and_refine_dustbin_uot(batch)
        if step >= 150:
            recent_fracs.append(mem.last_count_refined.item() / 64.0)

    tau_final = mem.dustbin_threshold.item()
    mean_frac = sum(recent_fracs) / len(recent_fracs)
    assert tau_final <= 1.0, f"Quantile-controlled tau_ins must never exceed 1.0, got {tau_final:.4f}"
    assert 0.18 <= mean_frac <= 0.42, (
        f"Expected active refinement near 0.30 (never 0/B), got {mean_frac:.2%} (tau={tau_final:.4f})"
    )


def test_pre_head_routing_space_separates_dense_vs_novel_and_refines_both_banks():
    """Pre-head Dustbin UOT routes on backbone features even when post-head features collapse."""
    torch.manual_seed(21)
    mem = _make_memory(
        K=64,
        partition_size=16,
        out_dim=16,
        routing_space="pre_head",
        routing_dim=48,
        eviction_mode="novelty_clock",
        threshold_initial=0.50,
        ot_eps=0.02,
        ot_slot_capacity=8.0,
        refinement_ratio=0.50,
        adapt_dustbin=False,
    )
    assert mem.routing_queue is not None and mem.routing_queue.shape == (48, 64)

    # Seed pre-head routing_queue with 4 orthonormal head anchors (dims 0..3) and orthogonal bg (dims 16..47)
    head_route = torch.eye(48)[:4]
    mem.routing_queue[:, :4] = head_route.T
    bg = torch.randn(48, 60)
    bg[:16, :] = 0.0
    mem.routing_queue[:, 4:] = F.normalize(bg, dim=0)

    # Deliberately collapse post-head queue & queries onto a single vector so post-head routing would be blind!
    collapsed = F.normalize(torch.ones(16), dim=0)
    mem.queue.copy_(collapsed.unsqueeze(1).repeat(1, 64))

    # 8 redundant head queries (matching dims 0..3 in pre-head) + 8 novel tail queries (dims 4..11 in pre-head)
    q_head_route = F.normalize(head_route.repeat(2, 1) + torch.randn(8, 48) * 0.03, dim=1)
    q_tail_route = torch.eye(48)[4:12]
    route_batch = torch.cat([q_head_route, q_tail_route], dim=0)
    proto_batch = F.normalize(collapsed.unsqueeze(0) + torch.randn(16, 16) * 0.01, dim=1)

    insert_mask = mem._route_and_refine(proto_batch, routing_embeds=route_batch)
    # Head queries must refine (not insert), novel tail queries must insert
    assert not insert_mask[:8].any(), f"Expected head queries to refine in pre_head space, got {insert_mask[:8]}"
    assert insert_mask[8:].all(), f"Expected novel tail queries to insert in pre_head space, got {insert_mask[8:]}"
    assert mem._last_insert_second_chance is not None
    assert mem._last_insert_second_chance.shape == (8,)

    # Verify forward_global end-to-end with teacher_routing_embeds updates both banks cleanly
    student = F.normalize(torch.randn(2, 16, 16), dim=-1)
    teacher = proto_batch.unsqueeze(0).repeat(2, 1, 1)
    teacher_pre = route_batch.unsqueeze(0).repeat(2, 1, 1)
    mem.forward_global(
        student,
        teacher,
        student_temp=0.1,
        teacher_temp=0.07,
        update_memory=True,
        true_labels=torch.arange(16),
        teacher_routing_embeds=teacher_pre,
    )
    assert not torch.isnan(mem.routing_queue).any()
    assert not torch.isnan(mem.queue).any()


def test_novelty_clock_eviction_protects_isolated_tail_over_redundant_head():
    """Novelty-Protected Clock grants second chance to isolated insertions and evicts redundant ones first."""
    mem = _make_memory(
        K=8,
        partition_size=4,
        out_dim=8,
        target_update_size=4,
        eviction_mode="novelty_clock",
        max_age_multiplier=4.0,
    )
    mem.queue_ptr.fill_(0.0)
    mem.queue_age.fill_(1.0)
    mem.queue_second_chance.zero_()

    # Insert 4 keys: slots 0,1 are high-novelty (sc=1.0), slots 2,3 are redundant (sc=0.0)
    batch1 = F.normalize(torch.randn(4, 8), dim=1)
    sc1 = torch.tensor([1.0, 1.0, 0.0, 0.0])
    mem.update_queue(batch1, init_second_chance=sc1)
    saved_tail_0 = mem.queue[:, 0].clone()
    saved_tail_1 = mem.queue[:, 1].clone()

    # Fill slots 4..7 with unprotected keys, advancing ptr back to 0
    mem.update_queue(F.normalize(torch.randn(4, 8), dim=1), init_second_chance=torch.zeros(4))
    assert int(mem.queue_ptr.item()) == 0

    # Insert 2 more keys: ptr starts at 0 -> must SKIP novel slots 0,1 (granting 2 second chances) and evict 2,3!
    mem.update_queue(F.normalize(torch.randn(2, 8), dim=1), init_second_chance=torch.zeros(2))
    assert torch.allclose(mem.queue[:, 0], saved_tail_0), "Novel slot 0 must survive Sweep 1"
    assert torch.allclose(mem.queue[:, 1], saved_tail_1), "Novel slot 1 must survive Sweep 1"
    assert mem.last_second_chances_granted.item() == 2.0
    assert mem.queue_second_chance[0].item() == 0.0 and mem.queue_second_chance[1].item() == 0.0
    assert int(mem.queue_ptr.item()) == 4


def test_learnable_logit_scale_cam_head_and_parametric_compat():
    """Learnable 1-scalar logit scale flows gradients, uses zero weight decay, and stays Parametric-compatible."""
    head = CAMHead(
        in_dim=32,
        out_dim=64,
        hidden_dim=64,
        bottleneck_dim=16,
        nlayers=2,
        learnable_logit_scale=True,
        logit_scale_init=1.25,
        logit_scale_max=2.5,
    )
    # Simulate train.py NaN meta-init before init_weights()
    for p in head.parameters():
        p.data.fill_(math.nan)
    head.init_weights()
    assert head.logit_scale_gamma is not None and head.logit_scale_gamma.shape == (16,)
    assert not torch.isnan(head.logit_scale_gamma).any()

    # Zero weight decay automatically via "gamma" in parameter name
    groups = get_params_groups_with_decay_fsdp(head)
    gamma_groups = [g for g in groups if "logit_scale_gamma" in g["name"]]
    assert len(gamma_groups) == 1 and gamma_groups[0]["wd_multiplier"] == 0.0

    x = torch.randn(2, 8, 32)
    z_s, s_scale = head(x, return_logit_scale=True)
    assert abs(s_scale.item() - 1.25) < 1e-4

    mem = _make_memory(K=64, partition_size=16, out_dim=16, num_tasks=2, routing_mode="fifo", refinement_ratio=0.0)
    z_t = F.normalize(torch.randn(2, 8, 16), dim=-1)
    s_list, t_list = mem.forward_global(
        z_s,
        z_t,
        student_temp=0.1,
        teacher_temp=0.07,
        update_memory=False,
        student_logit_scale=s_scale,
        teacher_logit_scale=s_scale.detach(),
    )
    loss = sum(-(t * F.log_softmax(s / 0.1, dim=-1)).sum(dim=-1).mean() for s, t in zip(s_list, t_list))
    loss.backward()
    assert head.logit_scale_gamma.grad is not None and head.logit_scale_gamma.grad.abs().sum().item() > 0.0

    # ParametricDINOHead must also unpack cleanly when return_logit_scale=True
    phead = ParametricDINOHead(in_dim=32, out_dim=64, hidden_dim=64, bottleneck_dim=16, nlayers=2)
    p_out, p_scale = phead(torch.randn(4, 32), return_logit_scale=True)
    assert p_out.shape == (4, 64) and abs(p_scale.item() - 1.0) < 1e-5


if __name__ == "__main__":
    tests = [
        test_nan_meta_init_clean,
        test_dustbin_uot_anti_black_hole_capacity,
        test_dustbin_uot_complexity_adaptive_elastic_routing,
        test_transport_weighted_centroid_refinement,
        test_clock_eviction_second_chance_and_staleness_cap,
        test_clock_eviction_unique_victims_across_two_passes,
        test_passive_fifo_baseline_and_forward_gradients,
        test_cam_head_no_dead_last_layer,
        test_dustbin_uot_entropy_offset_prevents_late_training_saturation,
        test_dustbin_uot_quantile_adaptation_never_degenerates_to_zero_refinement,
        test_pre_head_routing_space_separates_dense_vs_novel_and_refines_both_banks,
        test_novelty_clock_eviction_protects_isolated_tail_over_redundant_head,
        test_learnable_logit_scale_cam_head_and_parametric_compat,
    ]
    for fn in tests:
        fn()
        print(f"PASS: {fn.__name__}")
    print(f"All {len(tests)} OT-CAM tests passed!")
