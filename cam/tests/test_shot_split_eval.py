"""Behavioral tests for Many/Medium/Few-shot split metrics, evaluators, and DCP backbone loading."""

import json
import sys
from pathlib import Path

import torch
import torch.distributed.checkpoint as dcp
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from cam.eval.knn import _log_and_format_results_dict
from cam.eval.metrics.classification import (
    ClassGroupTop1Accuracy,
    ClassificationMetricType,
    attach_shot_split_metrics,
    build_classification_metric,
    build_shot_class_groups,
    load_class_groups,
)
from cam.models import load_backbone_from_dcp_checkpoint
from cam.tests.test_nonuniform_data import _make_synthetic_quix_in1k


def test_build_shot_class_groups_exact_boundaries():
    """Verify ImageNet-LT boundaries: Many > 100, Medium in [20, 100], Few < 20."""
    class_counts = {
        0: 101,  # many
        1: 500,  # many
        2: 100,  # medium (upper inclusive boundary)
        3: 50,   # medium
        4: 20,   # medium (lower inclusive boundary)
        5: 19,   # few
        6: 5,    # few
        7: 0,    # few
    }
    groups = build_shot_class_groups(class_counts, many_threshold=100, medium_threshold=20)
    assert groups == {
        "many": [0, 1],
        "medium": [2, 3, 4],
        "few": [5, 6, 7],
    }


def test_shot_split_metrics_and_metric_collection():
    """Verify exact Overall, Many, Medium, and Few Top-1 accuracies on a worked example."""
    num_classes = 6
    class_groups = {"many": [0, 1], "medium": [2, 3], "few": [4, 5]}
    # 4 balanced samples per class:
    # class 0: 4/4 (1.00), class 1: 2/4 (0.50) -> many = 0.75
    # class 2: 3/4 (0.75), class 3: 1/4 (0.25) -> medium = 0.50
    # class 4: 1/4 (0.25), class 5: 0/4 (0.00) -> few = 0.125
    # overall: 11/24
    per_class_hits = [4, 2, 3, 1, 1, 0]
    targets_list: list[int] = []
    preds_list: list[torch.Tensor] = []
    for cls_id, hits in enumerate(per_class_hits):
        for sample_i in range(4):
            targets_list.append(cls_id)
            logits = torch.zeros(num_classes)
            pred_cls = cls_id if sample_i < hits else (cls_id + 1) % num_classes
            logits[pred_cls] = 5.0
            preds_list.append(logits)

    preds = torch.stack(preds_list, dim=0)
    targets = torch.tensor(targets_list, dtype=torch.long)

    # 1. Composed inside MetricCollection alongside standard Top-1/Top-5 over two mini-batches
    base_metrics = build_classification_metric(ClassificationMetricType.MEAN_ACCURACY, num_classes=num_classes)
    combined = attach_shot_split_metrics(base_metrics, num_classes=num_classes, class_groups=class_groups)
    cloned = combined.clone()
    cloned.update(preds[:12], targets[:12])
    cloned.update(preds[12:], targets[12:])
    res = cloned.compute()
    assert abs(res["top-1"].item() - 11.0 / 24.0) < 1e-6
    assert abs(res["many-top-1"].item() - 0.75) < 1e-6
    assert abs(res["medium-top-1"].item() - 0.50) < 1e-6
    assert abs(res["few-top-1"].item() - 0.125) < 1e-6

    # 2. Empty group gracefully returns 0.0 without NaN
    empty_metric = ClassGroupTop1Accuracy(num_classes=num_classes, class_ids=[])
    empty_metric.update(preds, targets)
    assert empty_metric.compute().item() == 0.0


def test_load_class_groups_from_lt_json_skew_metadata_and_dataset_str(tmp_path: Path):
    """load_class_groups supports lt_train.json, skew_metadata.json, and skewed dataset strings."""
    # 1. ImageNet-LT sample-key list + synset_match.json
    synsets = ["n00000000", "n00000001", "n00000002", "n00000003"]
    (tmp_path / "synset_match.json").write_text(json.dumps(synsets), encoding="utf-8")
    lt_keys = (
        [f"n00000000_{i}" for i in range(120)]  # many (>100)
        + [f"n00000001_{i}" for i in range(50)]  # medium (20..100)
        + [f"n00000002_{i}" for i in range(10)]  # few (<20)
        # class 3 has 0 samples -> few (<20)
    )
    lt_path = tmp_path / "lt_train.json"
    lt_path.write_text(json.dumps(lt_keys), encoding="utf-8")

    lt_groups = load_class_groups(str(lt_path), num_classes=4)
    assert lt_groups == {"many": [0], "medium": [1], "few": [2, 3]}

    # 2. Skew metadata JSON with explicit class_groups
    skew_path = tmp_path / "skew_metadata.json"
    skew_path.write_text(
        json.dumps({"class_groups": {"head": [0, 2], "tail": [1, 3]}}),
        encoding="utf-8",
    )
    skew_groups = load_class_groups(str(skew_path), num_classes=4)
    assert skew_groups == {"head": [0, 2], "tail": [1, 3]}

    # 3. Frequency-Skewed ImageNetQuix dataset string resolves head/tail (not all-"many")
    quix_root = _make_synthetic_quix_in1k(tmp_path / "quix", num_classes=10, per_class_train=6)
    skew_ds_str = f"ImageNetQuix:split=TRAIN:root={quix_root}:skew_classes=3:skew_factor=5:skew_seed=0"
    ds_groups = load_class_groups(skew_ds_str, num_classes=10)
    assert set(ds_groups.keys()) == {"head", "tail"}
    assert len(ds_groups["head"]) == 3 and len(ds_groups["tail"]) == 7


def test_knn_results_formatter_includes_shot_splits():
    """k-NN formatter preserves Top-1, Top-5, and all Many/Medium/Few split keys."""
    single_try = {
        20: {
            "top-1": 55.0,
            "top-5": 78.0,
            "many-top-1": 65.0,
            "medium-top-1": 52.0,
            "few-top-1": 38.0,
        }
    }
    formatted = _log_and_format_results_dict(single_try, few_shot_n_tries=1)
    assert formatted["20 Top 1"] == 55.0
    assert formatted["20 Top 5"] == 78.0
    assert formatted["20 Many Top 1"] == 65.0
    assert formatted["20 Medium Top 1"] == 52.0
    assert formatted["20 Few Top 1"] == 38.0

    multi_try = {
        20: {
            "top-1_mean": 55.0,
            "top-1_std": 0.5,
            "many-top-1_mean": 65.0,
            "many-top-1_std": 0.4,
        }
    }
    formatted_multi = _log_and_format_results_dict(multi_try, few_shot_n_tries=3)
    assert formatted_multi["20 Top 1"] == 55.0
    assert formatted_multi["20 Many Top 1"] == 65.0


def test_results_save_from_dict_writes_csv_with_shot_splits(tmp_path: Path):
    """save_from_dict writes valid CSV even without pandas installed."""
    from cam.eval import results as eval_results

    csv_path = tmp_path / "results-knn.csv"
    eval_results.save_from_dict(
        {"20 Top 1": 55.0, "20 Many Top 1": 65.0, "20 Medium Top 1": 52.0, "20 Few Top 1": 38.0},
        csv_path,
    )
    lines = csv_path.read_text(encoding="utf-8").strip().splitlines()
    assert lines[0] == "20 Top 1,20 Many Top 1,20 Medium Top 1,20 Few Top 1"
    assert [float(v) for v in lines[1].split(",")] == [55.0, 65.0, 52.0, 38.0]


def test_load_backbone_from_full_training_dcp_checkpoint(tmp_path: Path):
    """load_backbone_from_dcp_checkpoint extracts model_ema.backbone cleanly from full training DCP ckpts."""
    import inspect

    torch.manual_seed(0)
    src_backbone = nn.Sequential(nn.Linear(8, 16), nn.ReLU(), nn.Linear(16, 4))
    full_model = nn.ModuleDict(
        {
            "model_ema": nn.ModuleDict({"backbone": src_backbone, "cam_head": nn.Linear(4, 4)}),
            "student": nn.ModuleDict({"backbone": nn.Sequential(nn.Linear(8, 16), nn.ReLU(), nn.Linear(16, 4))}),
        }
    )

    ckpt_dir = tmp_path / "ckpt_9"
    state_dict = {"iteration": 9, "model": full_model.state_dict()}
    writer = dcp.FileSystemWriter(ckpt_dir)
    if "no_dist" in inspect.signature(dcp.save).parameters:
        dcp.save(state_dict, storage_writer=writer, no_dist=True)
    else:
        dcp.state_dict_saver._save_state_dict(state_dict, storage_writer=writer, no_dist=True)

    dst_backbone = nn.Sequential(nn.Linear(8, 16), nn.ReLU(), nn.Linear(16, 4))
    load_backbone_from_dcp_checkpoint(dst_backbone, ckpt_dir, no_dist=True)

    for (k_src, v_src), (k_dst, v_dst) in zip(
        src_backbone.state_dict().items(),
        dst_backbone.state_dict().items(),
    ):
        assert k_src == k_dst
        assert torch.allclose(v_src, v_dst), f"Mismatch in loaded DCP weight {k_dst}"
