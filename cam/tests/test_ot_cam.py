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
    """Pre-head Dustbin UOT routes on backbone features, refines both banks, and falls back safely."""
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
        refinement_momentum=0.50,
        adapt_dustbin=False,
    )
    assert mem.routing_queue is not None and mem.routing_queue.shape == (48, 64)

    # Seed pre-head routing_queue with 4 orthonormal head anchors (dims 0..3) and orthogonal bg (dims 16..47)
    head_route = torch.eye(48)[:4]
    mem.routing_queue[:, :4] = head_route.T
    bg = torch.randn(48, 60)
    bg[:16, :] = 0.0
    mem.routing_queue[:, 4:] = F.normalize(bg, dim=0)

    # Deliberately collapse post-head queue onto e_0 while queries point toward e_1 so we can verify
    # that pre_head routing refines BOTH queue and routing_queue on matched slots 0..3.
    q_init_proto = torch.zeros(16)
    q_init_proto[0] = 1.0
    mem.queue.copy_(q_init_proto.unsqueeze(1).repeat(1, 64))
    route_before = mem.routing_queue[:, :4].clone()

    # 8 redundant head queries (matching dims 0..3 in pre-head, tilted toward dim 12) + 8 novel tail queries (dims 4..11)
    tilt = torch.zeros(48)
    tilt[12] = 0.25
    q_head_route = F.normalize(head_route.repeat(2, 1) + tilt.unsqueeze(0), dim=1)
    q_tail_route = torch.eye(48)[4:12]
    route_batch = torch.cat([q_head_route, q_tail_route], dim=0)

    proto_target = F.normalize(torch.tensor([0.8, 0.6] + [0.0] * 14), dim=0)
    proto_batch = proto_target.unsqueeze(0).repeat(16, 1)

    insert_mask = mem._route_and_refine(proto_batch, routing_embeds=route_batch)
    # Head queries must refine (not insert), novel tail queries must insert
    assert not insert_mask[:8].any(), f"Expected head queries to refine in pre_head space, got {insert_mask[:8]}"
    assert insert_mask[8:].all(), f"Expected novel tail queries to insert in pre_head space, got {insert_mask[8:]}"
    # Both queue and routing_queue must have refined matched slots 0..3 toward their centroids
    assert (mem.queue[1, :4] > 0.1).all(), "Expected post-head queue slots 0..3 to refine toward proto_target"
    assert (mem.routing_queue[12, :4] > 0.05).all(), "Expected pre-head routing_queue slots 0..3 to refine toward tilt"
    assert not torch.allclose(mem.routing_queue[:, :4], route_before)

    # Fallback safety: calling solve_dustbin_uot or _route_and_refine without routing_embeds must not crash
    _, _, _, q_fallback = mem.solve_dustbin_uot(proto_batch)
    assert q_fallback.shape == (16,)
    fallback_mask = mem._route_and_refine(proto_batch, routing_embeds=None)
    assert fallback_mask.shape == (16,)

    # Verify forward_global end-to-end writes novel tail queries into routing_queue as well as queue
    mem.queue_ptr.fill_(10.0)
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
    assert not torch.isnan(mem.routing_queue).any() and not torch.isnan(mem.queue).any()
    # The 8 novel tail queries (eye[4:12]) should now be written into routing_queue[:, 10:18]
    inserted_route_sims = (q_tail_route @ mem.routing_queue[:, 10:18]).max(dim=1).values
    assert (inserted_route_sims > 0.999).all(), "Expected novel tail queries to be inserted into routing_queue"


def test_novelty_clock_eviction_protects_isolated_tail_over_redundant_head():
    """Novelty-Protected Clock disables hit-slot protection, splits inserted isolation at median, and protects tails."""
    torch.manual_seed(31)
    mem = _make_memory(
        K=12,
        partition_size=4,
        out_dim=16,
        target_update_size=6,
        eviction_mode="novelty_clock",
        threshold_initial=0.70,
        ot_eps=0.02,
        ot_slot_capacity=8.0,
        clock_hit_threshold=0.05,
        max_age_multiplier=4.0,
        adapt_dustbin=False,
    )
    # Seed slot 0 with e_0; all other slots with e_15 (orthogonal to dims 0..14)
    mem.queue.zero_()
    mem.queue[0, 0] = 1.0
    mem.queue[15, 1:] = 1.0
    mem.queue_ptr.fill_(4.0)
    mem.queue_age.fill_(1.0)
    mem.queue_second_chance.zero_()

    # Batch of 6 queries:
    # - 2 strong head matches to slot 0 (cos = 1.0 > tau=0.70 -> refined; MUST NOT set second_chance[0]=1!)
    # - 2 borderline insertions (cos = 0.55 to slot 0 -> inserted, higher max_sim -> second_chance = 0.0)
    # - 2 maximally isolated tail insertions (cos = 0.0 to bank -> inserted, lowest max_sim -> second_chance = 1.0)
    q_head = torch.zeros(2, 16)
    q_head[:, 0] = 1.0
    q_border = torch.zeros(2, 16)
    q_border[:, 0] = 0.55
    q_border[:, 1] = math.sqrt(1.0 - 0.55**2)
    q_tail = torch.zeros(2, 16)
    q_tail[0, 2] = 1.0
    q_tail[1, 3] = 1.0
    batch = torch.cat([q_head, q_border, q_tail], dim=0)

    insert_mask = mem._route_and_refine(batch)
    assert insert_mask.tolist() == [False, False, True, True, True, True]
    # Crucial: novelty_clock must NOT grant second_chance to hit/refined head slot 0!
    assert mem.queue_second_chance[0].item() == 0.0, "novelty_clock must not protect refined head slots"
    assert mem._last_insert_second_chance is not None
    # Borderline insertions (sim=0.55) get 0.0; isolated tail insertions (sim=0.0) get 1.0
    assert mem._last_insert_second_chance.tolist() == [0.0, 0.0, 1.0, 1.0]

    mem.update_queue(batch[insert_mask], init_second_chance=mem._last_insert_second_chance)
    # Inserted into slots 4,5 (border, sc=0) and 6,7 (tail, sc=1); ptr is now 8
    assert mem.queue_second_chance[4:6].sum().item() == 0.0
    assert mem.queue_second_chance[6:8].sum().item() == 2.0
    saved_tail_6 = mem.queue[:, 6].clone()
    saved_tail_7 = mem.queue[:, 7].clone()

    # Sweep around the ring with 8 unprotected keys: ptr=8 -> fills 8..11, 0..3 -> ptr=4
    mem.update_queue(F.normalize(torch.randn(8, 16), dim=1), init_second_chance=torch.zeros(8))
    assert int(mem.queue_ptr.item()) == 4

    # Insert 2 more keys starting at ptr=4: evicts borderline slots 4,5; next 2 evicts 8,9 while SKIPPING tail 6,7!
    mem.update_queue(F.normalize(torch.randn(4, 16), dim=1), init_second_chance=torch.zeros(4))
    assert torch.allclose(mem.queue[:, 6], saved_tail_6), "Isolated tail slot 6 must survive Sweep 1"
    assert torch.allclose(mem.queue[:, 7], saved_tail_7), "Isolated tail slot 7 must survive Sweep 1"
    assert mem.last_second_chances_granted.item() == 2.0
    assert mem.queue_second_chance[6:8].sum().item() == 0.0


def test_learnable_logit_scale_cam_head_and_parametric_compat():
    """Learnable 1-scalar logit scale flows gradients on DINO & iBOT, clamps cleanly, and returns None when disabled."""
    # Disabled (default): returns None so opted-out Partitioned Sinkhorn-Knopp avoids fp32 upcasting
    default_head = CAMHead(in_dim=32, out_dim=64, hidden_dim=64, bottleneck_dim=16, nlayers=2)
    z_def, s_def = default_head(torch.randn(4, 32), return_logit_scale=True)
    assert z_def.shape == (4, 16) and s_def is None

    head = CAMHead(
        in_dim=32,
        out_dim=64,
        hidden_dim=64,
        bottleneck_dim=16,
        nlayers=2,
        learnable_logit_scale=True,
        logit_scale_init=1.25,
        logit_scale_min=0.5,
        logit_scale_max=2.5,
    )
    # Simulate train.py NaN meta-init before init_weights()
    for p in head.parameters():
        p.data.fill_(math.nan)
    head.init_weights()
    assert head.logit_scale_gamma is not None and head.logit_scale_gamma.shape == (16,)
    assert not torch.isnan(head.logit_scale_gamma).any()

    # Verify lower & upper clamping [0.5, 2.5]
    with torch.no_grad():
        head.logit_scale_gamma.fill_(10.0)
        assert abs(head._compute_logit_scale().item() - 2.5) < 1e-5
        head.logit_scale_gamma.fill_(-10.0)
        assert abs(head._compute_logit_scale().item() - 0.5) < 1e-5
        head.logit_scale_gamma.fill_(math.log(1.25))

    # Zero weight decay automatically via "gamma" in parameter name
    groups = get_params_groups_with_decay_fsdp(head)
    gamma_groups = [g for g in groups if "logit_scale_gamma" in g["name"]]
    assert len(gamma_groups) == 1 and gamma_groups[0]["wd_multiplier"] == 0.0

    # Gradient flow through forward_global (DINO)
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

    # Gradient flow through forward_local (iBOT)
    head.zero_grad()
    zp_s, sp_scale = head(torch.randn(16, 32), return_logit_scale=True)
    zp_t = F.normalize(torch.randn(16, 16), dim=-1)
    sp_list, tp_list = mem.forward_local(
        zp_s,
        zp_t,
        student_temp=0.1,
        teacher_temp=0.07,
        student_logit_scale=sp_scale,
        teacher_logit_scale=sp_scale.detach(),
    )
    loss_p = sum(-(t * F.log_softmax(s / 0.1, dim=-1)).sum(dim=-1).mean() for s, t in zip(sp_list, tp_list))
    loss_p.backward()
    assert head.logit_scale_gamma.grad is not None and head.logit_scale_gamma.grad.abs().sum().item() > 0.0

    # ParametricDINOHead must unpack cleanly when return_logit_scale=True and return None scale
    phead = ParametricDINOHead(in_dim=32, out_dim=64, hidden_dim=64, bottleneck_dim=16, nlayers=2)
    p_out, p_scale = phead(torch.randn(4, 32), return_logit_scale=True)
    assert p_out.shape == (4, 64) and p_scale is None


def test_teacher_target_norm_softmax_ablation():
    """teacher_target_norm='softmax' bypasses Sinkhorn-Knopp, produces valid probs, and propagates gradients."""
    torch.manual_seed(17)
    mem_sm = _make_memory(
        K=64,
        partition_size=16,
        out_dim=16,
        num_tasks=2,
        routing_mode="dustbin_uot",
        teacher_target_norm="softmax",
    )
    mem_sk = _make_memory(
        K=64,
        partition_size=16,
        out_dim=16,
        num_tasks=2,
        routing_mode="dustbin_uot",
        teacher_target_norm="sinkhorn_knopp",
    )
    mem_sk.queue.copy_(mem_sm.queue)

    # Create a skewed teacher batch concentrated near slot 0 so Sinkhorn and plain softmax diverge
    base_dir = mem_sm.queue[:, 0].unsqueeze(0)
    z_t = F.normalize(base_dir + 0.05 * torch.randn(2, 16, 16), dim=-1)
    z_s = F.normalize(torch.randn(2, 16, 16), dim=-1).requires_grad_(True)
    scale = torch.tensor(1.5)

    torch.manual_seed(99)
    s_sm, t_sm = mem_sm.forward_global(
        z_s, z_t, student_temp=0.1, teacher_temp=0.07, update_memory=False,
        student_logit_scale=scale, teacher_logit_scale=scale,
    )
    torch.manual_seed(99)
    s_sk, t_sk = mem_sk.forward_global(
        z_s.detach(), z_t, student_temp=0.1, teacher_temp=0.07, update_memory=False,
        student_logit_scale=scale, teacher_logit_scale=scale,
    )

    assert len(s_sm) == 2 and len(t_sm) == 2
    for t_prob in t_sm:
        assert torch.isfinite(t_prob).all()
        assert torch.allclose(t_prob.sum(dim=-1), torch.ones_like(t_prob[..., 0]), atol=1e-5)
    # Softmax must genuinely differ from Sinkhorn-Knopp on a skewed batch
    assert not torch.allclose(t_sm[0], t_sk[0], atol=1e-3), "Expected softmax targets to differ from Sinkhorn-Knopp"

    loss = sum(-(t * F.log_softmax(s / 0.1, dim=-1)).sum(dim=-1).mean() for s, t in zip(s_sm, t_sm))
    loss.backward()
    assert z_s.grad is not None and torch.isfinite(z_s.grad).all() and z_s.grad.abs().sum().item() > 0.0

    # Invalid mode must fail fast
    try:
        _make_memory(K=32, partition_size=8, teacher_target_norm="invalid_mode")
    except AssertionError:
        pass
    else:
        raise AssertionError("Expected invalid teacher_target_norm to raise AssertionError")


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
        test_teacher_target_norm_softmax_ablation,
    ]
    for fn in tests:
        fn()
        print(f"PASS: {fn.__name__}")
    print(f"All {len(tests)} OT-CAM tests passed!")
