"""Behavioral tests for the shared-scaffold Parametric DINOv3 baseline."""

import math
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from omegaconf import OmegaConf

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from cam.configs.config import get_default_config
from cam.layers.cam_head import CAMHead, ParametricDINOHead
from cam.loss.ibot_patch_loss import iBOTPatchLoss
from cam.train.cam_meta_arch import ParametricDINOMetaArch


def _make_tiny_parametric_cfg():
    base = get_default_config()
    overrides = OmegaConf.create(
        {
            "MODEL": {"META_ARCHITECTURE": "ParametricDINOMetaArch", "DEVICE": "cpu", "DTYPE": "float32"},
            "dino": {
                "head_n_prototypes": 64,
                "head_bottleneck_dim": 16,
                "head_hidden_dim": 32,
                "head_nlayers": 2,
                "koleo_loss_weight": 0.1,
            },
            "ibot": {
                "head_n_prototypes": 64,
                "head_bottleneck_dim": 16,
                "head_hidden_dim": 32,
                "head_nlayers": 2,
                "separate_head": True,
            },
            "student": {
                "arch": "vit_small",
                "patch_size": 16,
                "pos_embed_type": "rope",
                "pos_embed_rope_dtype": "fp32",
            },
            "crops": {
                "global_crops_size": 64,
                "local_crops_size": 32,
                "local_crops_number": 2,
            },
            "optim": {"epochs": 1},
            "train": {"OFFICIAL_EPOCH_LENGTH": 10},
        }
    )
    return OmegaConf.merge(base, overrides)


def test_parametric_dino_head_shape_init_and_param_delta():
    """ParametricDINOHead adds exactly bottleneck_dim * out_dim weights over CAMHead and clears NaN init."""
    cam_head = CAMHead(in_dim=64, out_dim=128, hidden_dim=32, bottleneck_dim=16, nlayers=3)
    para_head = ParametricDINOHead(in_dim=64, out_dim=128, hidden_dim=32, bottleneck_dim=16, nlayers=3)

    # Simulate train.py NaN meta-init check
    para_head._apply(lambda t: torch.full_like(t, math.nan), recurse=True)
    para_head.init_weights()
    for name, p in para_head.named_parameters():
        assert not torch.isnan(p).any(), f"Parameter {name} still NaN after init_weights()"

    cam_params = sum(p.numel() for p in cam_head.parameters())
    para_params = sum(p.numel() for p in para_head.parameters())
    assert para_params - cam_params == 16 * 128

    x = torch.randn(4, 64)
    logits = para_head(x)
    assert logits.shape == (4, 128)
    assert torch.isfinite(logits).all()

    bottleneck = para_head(x, no_last_layer=True)
    assert bottleneck.shape == (4, 16)
    assert torch.allclose(bottleneck.norm(dim=-1), torch.ones(4), atol=1e-5)


def test_ibot_sinkhorn_knopp_single_process_cpu():
    """iBOTPatchLoss.sinkhorn_knopp_teacher runs without distributed init or forced torch.compile."""
    loss_fn = iBOTPatchLoss(patch_out_dim=64)
    loss_fn.init_weights()
    teacher_logits = torch.randn(12, 64)
    n_masked = torch.tensor([12], dtype=torch.long)
    probs = loss_fn.sinkhorn_knopp_teacher(teacher_logits, teacher_temp=0.07, n_masked_patches_tensor=n_masked)
    assert probs.shape == (12, 64)
    assert torch.isfinite(probs).all()
    assert torch.allclose(probs.sum(dim=-1), torch.ones(12), atol=1e-4)


def test_parametric_meta_arch_has_no_memory_and_computes_losses_with_gradients():
    """ParametricDINOMetaArch omits memory banks, initializes cleanly, and backprops all DINO/iBOT/KoLeo losses."""
    cfg = _make_tiny_parametric_cfg()
    model = ParametricDINOMetaArch(cfg)
    assert not hasattr(model, "class_memory"), "ParametricDINOMetaArch must not allocate dead class_memory"
    assert not hasattr(model, "patch_memory"), "ParametricDINOMetaArch must not allocate dead patch_memory"

    model._apply(
        lambda t: torch.full_like(
            t,
            fill_value=math.nan if t.dtype.is_floating_point else (2 ** (t.dtype.itemsize * 8 - 1) - 1),
            device="cpu",
        ),
        recurse=True,
    )
    model.init_weights()
    for name, buf in model.named_buffers():
        if buf.dtype.is_floating_point:
            assert not torch.isnan(buf).any(), f"Buffer {name} still NaN after init_weights()"

    # Run loss seam with real parametric heads to verify Sinkhorn targets and gradient flow
    B, n_global, n_local, D, K, n_patches = 2, 2, 2, model.embed_dim, 64, 16
    s_g_cls_pre = F.normalize(torch.randn(n_global, B, D), dim=-1).requires_grad_(True)
    s_l_cls_pre = F.normalize(torch.randn(n_local, B, D), dim=-1).requires_grad_(True)
    t_g_cls_pre = F.normalize(torch.randn(n_global, B, D), dim=-1)

    masks = torch.zeros(n_global * B, n_patches, dtype=torch.bool)
    masks[:, :4] = True
    n_masked = int(masks.sum().item())
    mask_indices_list = torch.arange(n_masked, dtype=torch.long)
    masks_weight = torch.full((n_masked,), 0.25, dtype=torch.float32)

    s_patch_pre = F.normalize(torch.randn(n_masked, D), dim=-1).requires_grad_(True)
    t_patch_pre = F.normalize(torch.randn(n_masked, D), dim=-1)

    with torch.no_grad():
        t_cls_logits = model.teacher.cam_head(t_g_cls_pre.flatten(0, 1))
        t_cls_centered = model.dino_loss.sinkhorn_knopp_teacher(t_cls_logits, teacher_temp=0.07).unflatten(
            0, (n_global, B)
        )
        t_patch_logits = model.teacher.ibot_head(t_patch_pre)
        t_patch_centered = model.ibot_patch_loss.sinkhorn_knopp_teacher(
            t_patch_logits,
            teacher_temp=0.07,
            n_masked_patches_tensor=torch.tensor([n_masked], dtype=torch.long),
        )

    s_g_logits = model.student.cam_head(s_g_cls_pre.flatten(0, 1)).unflatten(0, (n_global, B))
    s_l_logits = model.student.cam_head(s_l_cls_pre.flatten(0, 1)).unflatten(0, (n_local, B))
    s_patch_logits = model.student.ibot_head(s_patch_pre)

    loss, loss_dict = model.compute_losses(
        teacher_global={"cls_centered": t_cls_centered, "masked_patch_centered": t_patch_centered},
        student_global={
            "cls_pre_head": s_g_cls_pre,
            "cls_after_head": s_g_logits,
            "masked_patch_after_head": s_patch_logits,
        },
        student_local={"cls_after_head": s_l_logits},
        gram_global={},
        masks=masks,
        mask_indices_list=mask_indices_list,
        masks_weight=masks_weight,
        iteration=0,
        teacher_temp=0.07,
        image_targets=torch.zeros(B, dtype=torch.long),
    )

    assert torch.isfinite(loss)
    for key in ("dino_local_crops_loss", "dino_global_crops_loss", "koleo_loss", "ibot_loss"):
        assert key in loss_dict and torch.isfinite(loss_dict[key])

    loss.backward()
    assert model.student.cam_head.last_layer.weight.grad is not None
    assert model.student.ibot_head.last_layer.weight.grad is not None
    assert torch.isfinite(model.student.cam_head.last_layer.weight.grad).all()
    assert torch.isfinite(model.student.ibot_head.last_layer.weight.grad).all()
