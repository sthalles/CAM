"""Fast config, scheduler, and dataset-string dry-run tests (catches SLURM config errors locally)."""

import sys
from pathlib import Path

from omegaconf import OmegaConf

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from cam.configs.config import get_default_config
from cam.data.loaders import _parse_dataset_str
from cam.fsdp.ac_compile_parallelize import should_reshard_after_forward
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
        "ImageNetQuix:split=TRAIN:root=/scratch/project_465003462/data/IN1k:skew_classes=100:skew_factor=10:skew_seed=3"
    )
    assert cls_sk.__name__ == "ImageNetQuix"
    assert kw_sk["skew_classes"] == 100 and kw_sk["skew_factor"] == 10 and kw_sk["skew_seed"] == 3


def test_all_lumi_configs_schedulers_and_storage_lean_checkpointing():
    """Every LUMI config under cam/configs/train/*lumi*.yaml builds valid schedulers and avoids per-epoch checkpoint bloat."""
    default_cfg = get_default_config()
    lumi_configs = sorted((REPO_ROOT / "cam/configs/train").glob("*lumi*.yaml"))
    assert len(lumi_configs) >= 3, f"Expected >= 3 LUMI configs, found {lumi_configs}"

    for cfg_path in lumi_configs:
        cfg = OmegaConf.merge(default_cfg, OmegaConf.load(cfg_path))
        schedules = build_schedulers(cfg)
        assert len(schedules) == 5, f"Unexpected scheduler count in {cfg_path.name}"
        expected_iters = cfg.optim.epochs * cfg.train.OFFICIAL_EPOCH_LENGTH
        assert len(schedules[0].schedule) == expected_iters, f"Schedule length mismatch in {cfg_path.name}"
        cls_, _ = _parse_dataset_str(cfg.train.dataset_path)
        assert cls_.__name__ == "ImageNetQuix", f"Unexpected dataset in {cfg_path.name}"
        # Mechanically forbid checkpoint/eval storage bloat across all LUMI configs
        assert cfg.checkpointing.period > cfg.train.OFFICIAL_EPOCH_LENGTH, (
            f"{cfg_path.name}: checkpointing.period must exceed 1 epoch to prevent storage bloat"
        )
        assert cfg.checkpointing.max_to_keep == 1, f"{cfg_path.name}: max_to_keep must be 1"
        assert cfg.checkpointing.keep_every > expected_iters, (
            f"{cfg_path.name}: keep_every must exceed total_iters ({expected_iters}) to avoid permanent 2 GB DCP copies"
        )
        assert expected_iters % cfg.evaluation.eval_period_iterations == 0, (
            f"{cfg_path.name}: eval_period_iterations must divide total_iters ({expected_iters}) so final teacher ckpt saves"
        )
        assert expected_iters // cfg.evaluation.eval_period_iterations <= 2, (
            f"{cfg_path.name}: keep at most 2 eval teacher snapshots (midpoint + final) to save LUMI storage"
        )
        # Dustbin UOT banks must use sharpened ot_eps <= 0.03 to prevent late-training 0/B FIFO collapse
        for bank_name in ("global_memory", "local_memory"):
            bank = cfg.get(bank_name)
            if bank is not None and bank.get("routing_mode") == "dustbin_uot":
                assert bank.ot_eps <= 0.03, (
                    f"{cfg_path.name} ({bank_name}): ot_eps={bank.ot_eps} must be <= 0.03 for sharp Dustbin UOT"
                )


def test_fsdp_reshard_policy_matches_sharding_strategy():
    """SHARD_GRAD_OP must disable reshard_after_forward to prevent concurrent backward AllGather/ReduceScatter."""
    default_cfg = get_default_config()
    lumi_cfg = OmegaConf.load(REPO_ROOT / "cam/configs/train/ot_cam_vitb_100ep_lumi.yaml")
    cfg = OmegaConf.merge(default_cfg, lumi_cfg)
    assert cfg.compute_precision.sharding_strategy == "SHARD_GRAD_OP"
    assert should_reshard_after_forward(cfg) is False

    cfg_full = OmegaConf.merge(cfg, {"compute_precision": {"sharding_strategy": "FULL_SHARD"}})
    assert should_reshard_after_forward(cfg_full) is True

    cfg_invalid = OmegaConf.merge(cfg, {"compute_precision": {"sharding_strategy": "TYPO_SHARD"}})
    try:
        should_reshard_after_forward(cfg_invalid)
    except ValueError as exc:
        assert "Unsupported sharding_strategy" in str(exc)
    else:
        raise AssertionError("Expected ValueError for unsupported sharding_strategy")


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


def test_all_shell_and_sbatch_scripts_syntax_valid():
    """Every tracked shell and SLURM script must pass `bash -n` syntax validation locally."""
    import subprocess

    scripts = sorted(
        list((REPO_ROOT / "scripts").rglob("*.sh")) + list((REPO_ROOT / "scripts").rglob("*.sbatch"))
    )
    assert len(scripts) >= 10
    for script in scripts:
        proc = subprocess.run(["bash", "-n", str(script)], capture_output=True, text=True, check=False)
        assert proc.returncode == 0, f"bash -n failed on {script.relative_to(REPO_ROOT)}: {proc.stderr}"


def test_cluster_sbatch_safety_and_minimum_gpu_contracts():
    """Enforce minimum-GPU defaults, ephemeral ports on shared nodes, and post-run ckpt pruning."""
    lumi_train = (REPO_ROOT / "scripts/lumi/train_cam.sbatch").read_text(encoding="utf-8")
    assert "#SBATCH --nodes=1" in lumi_train, "LUMI train_cam.sbatch must default to minimum 1-node (8 GPU) allocation"
    assert 'rm -rf "$OUT/ckpt"' in lumi_train, "LUMI train_cam.sbatch must auto-prune ckpt/ on clean completion"

    for rel_path in (
        "scripts/fox/eval_in1k_linear.sbatch",
        "scripts/fox/eval_fast_suite.sbatch",
        "scripts/fox/eval_ade20k.sbatch",
        "scripts/fox/eval_depth_nyu.sbatch",
        "scripts/fox/train_in1k_lt.sbatch",
        "scripts/olivia/train_in1k.sbatch",
        "scripts/olivia/train_in1k_lt.sbatch",
    ):
        content = (REPO_ROOT / rel_path).read_text(encoding="utf-8")
        assert "pick_free_port" in content, f"{rel_path}: must use ephemeral pick_free_port on shared nodes"
        assert "MASTER_PORT=29500" not in content, f"{rel_path}: forbidden hardcoded MASTER_PORT=29500"
        if "train_" in rel_path:
            assert "rm -rf" in content and "/ckpt" in content, f"{rel_path}: must auto-prune ckpt/ on clean completion"
            assert "GLOBAL_BS=1024" in content, f"{rel_path}: must preserve GLOBAL_BS=1024 parity"
        if rel_path in (
            "scripts/fox/eval_fast_suite.sbatch",
            "scripts/fox/eval_ade20k.sbatch",
            "scripts/fox/eval_depth_nyu.sbatch",
        ):
            assert "#SBATCH --gres=gpu:1" in content, f"{rel_path}: frozen dense/fast eval must use minimum 1-GPU allocation"

    for rel_path in (
        "scripts/lumi/eval_ade20k.sbatch",
        "scripts/lumi/eval_depth_nyu.sbatch",
    ):
        content = (REPO_ROOT / rel_path).read_text(encoding="utf-8")
        assert "#SBATCH --gpus-per-node=1" in content, f"{rel_path}: LUMI frozen dense eval must use minimum 1-GPU allocation"
        assert "GLOBAL_BS=16" in content, f"{rel_path}: LUMI frozen dense eval must preserve GLOBAL_BS=16 parity"
