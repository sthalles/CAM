"""Fast config, scheduler, and dataset-string dry-run tests (catches SLURM config errors locally)."""

import sys
from pathlib import Path

from omegaconf import OmegaConf

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from cam.configs.config import get_default_config
from cam.data.loaders import _parse_dataset_str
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
