"""Fast config, scheduler, and dataset-string dry-run tests (catches SLURM config errors locally)."""

import sys
from pathlib import Path

from omegaconf import OmegaConf

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from cam.configs.config import get_default_config
from cam.data.loaders import _parse_dataset_str
from cam.fsdp.ac_compile_parallelize import should_reshard_after_forward, unify_fsdp_comm_context
from cam.train.train import build_schedulers


def test_lumi_production_config_schedulers_valid():
    """Production LUMI OT-CAM config builds valid cosine schedules without assertions."""
    default_cfg = get_default_config()
    lumi_cfg = OmegaConf.load(REPO_ROOT / "cam/configs/train/ot_cam_vitb_100ep_lumi.yaml")
    cfg = OmegaConf.merge(default_cfg, lumi_cfg)
    schedules = build_schedulers(cfg)
    assert len(schedules) == 5
    expected_iters = cfg.optim.epochs * cfg.train.OFFICIAL_EPOCH_LENGTH
    assert len(schedules[0].schedule) == expected_iters


def test_lumi_smoke_overrides_schedulers_valid():
    """1-epoch smoke-test overrides satisfy CosineScheduler warmup/total_iters invariants."""
    default_cfg = get_default_config()
    lumi_cfg = OmegaConf.load(REPO_ROOT / "cam/configs/train/ot_cam_vitb_100ep_lumi.yaml")
    smoke_opts = OmegaConf.from_cli(
        [
            "optim.epochs=1",
            "optim.warmup_epochs=0",
            "optim.freeze_last_layer_epochs=0",
            "teacher.warmup_teacher_temp_epochs=1",
            "train.OFFICIAL_EPOCH_LENGTH=10",
        ]
    )
    cfg = OmegaConf.merge(default_cfg, lumi_cfg, smoke_opts)
    schedules = build_schedulers(cfg)
    assert len(schedules[0].schedule) == 10


def test_quix_dataset_string_parsing():
    """ImageNetQuix, ImageNetLTQuix, and skewed dataset strings parse cleanly."""
    cls_in1k, kw_in1k = _parse_dataset_str("ImageNetQuix:split=TRAIN:root=/scratch/project_465003462/data/IN1k")
    assert cls_in1k.__name__ == "ImageNetQuix"
    assert kw_in1k["split"].value == "train"

    cls_lt, kw_lt = _parse_dataset_str("ImageNetLTQuix:split=TRAIN:root=/scratch/project_465003462/data/IN1k")
    assert cls_lt.__name__ == "ImageNetQuix"
    assert kw_lt["index"] == "lt_train.json"

    cls_sk, kw_sk = _parse_dataset_str(
        "ImageNetQuix:split=TRAIN:root=/scratch/project_465003462/data/IN1k:skew_classes=100:skew_factor=10"
    )
    assert cls_sk.__name__ == "ImageNetQuix"
    assert kw_sk["skew_classes"] == 100 and kw_sk["skew_factor"] == 10


def test_fsdp_reshard_policy_matches_sharding_strategy():
    """SHARD_GRAD_OP must disable reshard_after_forward to prevent concurrent backward AllGather/ReduceScatter."""
    default_cfg = get_default_config()
    lumi_cfg = OmegaConf.load(REPO_ROOT / "cam/configs/train/ot_cam_vitb_100ep_lumi.yaml")
    cfg = OmegaConf.merge(default_cfg, lumi_cfg)
    assert cfg.compute_precision.sharding_strategy == "SHARD_GRAD_OP"
    assert should_reshard_after_forward(cfg) is False

    cfg_full = OmegaConf.merge(cfg, {"compute_precision": {"sharding_strategy": "FULL_SHARD"}})
    assert should_reshard_after_forward(cfg_full) is True


def test_unify_fsdp_comm_context_shares_single_context():
    """All trained submodels (backbone, cam_head, ibot_head) must bind to backbone's FSDPCommContext."""
    from types import SimpleNamespace
    import torch.nn as nn

    def _make_stub_fsdp_mod(tag: str):
        comm_ctx = SimpleNamespace(name=tag)
        param_group = SimpleNamespace(comm_ctx=comm_ctx)
        child_state = SimpleNamespace(_comm_ctx=comm_ctx, _fsdp_param_group=param_group)
        root_state = SimpleNamespace(
            _comm_ctx=comm_ctx,
            _fsdp_param_group=param_group,
            _state_ctx=SimpleNamespace(all_states=[]),
            lazy_called=False,
        )
        root_state._state_ctx.all_states = [root_state, child_state]

        def _lazy_init():
            root_state.lazy_called = True

        root_state._lazy_init = _lazy_init

        class _StubMod(nn.Module):
            def _get_fsdp_state(self):
                return root_state

        return _StubMod(), root_state, child_state

    backbone, bb_root, bb_child = _make_stub_fsdp_mod("backbone")
    cam_head, ch_root, ch_child = _make_stub_fsdp_mod("cam_head")
    ibot_head, ih_root, ih_child = _make_stub_fsdp_mod("ibot_head")

    student = nn.ModuleDict({"backbone": backbone, "cam_head": cam_head, "ibot_head": ibot_head})
    unify_fsdp_comm_context(student)

    shared = bb_root._comm_ctx
    for st in (bb_root, bb_child, ch_root, ch_child, ih_root, ih_child):
        assert st._comm_ctx is shared
        assert st._fsdp_param_group.comm_ctx is shared
    assert bb_root.lazy_called and ch_root.lazy_called and ih_root.lazy_called


def test_lumi_sbatch_scripts_export_required_multinode_env():
    """Both LUMI multi-node launchers must export Slingshot, MIOpen, fork-safe CXI, and NCCL error handling vars."""
    required_exports = (
        "SINGULARITYENV_NCCL_SOCKET_IFNAME=hsn0,hsn1,hsn2,hsn3",
        "SINGULARITYENV_MIOPEN_USER_DB_PATH=",
        "SINGULARITYENV_CXI_FORK_SAFE=1",
        "SINGULARITYENV_CXI_FORK_SAFE_HP=1",
        "SINGULARITYENV_FI_CXI_DISABLE_CQ_HUGETLB=1",
        "SINGULARITYENV_TORCH_NCCL_ASYNC_ERROR_HANDLING=1",
    )
    for rel_path in ("scripts/lumi/smoke_test.sbatch", "scripts/lumi/train_cam.sbatch"):
        content = (REPO_ROOT / rel_path).read_text(encoding="utf-8")
        for token in required_exports:
            assert token in content, f"Missing {token!r} in {rel_path}"
