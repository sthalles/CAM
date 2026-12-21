"""Validate balanced ImageNet-1K, ImageNet-LT, and Frequency-Skewed ImageNet on LUMI IN1k storage."""

import argparse
import json
from pathlib import Path

import numpy as np

from cam.data.augmentations import DataAugmentationDINO
from cam.data.loaders import make_dataset
from cam.eval.metrics.classification import build_shot_class_groups


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate LUMI ImageNetQuix regimes and export skew metadata.")
    parser.add_argument("--root", default="/scratch/project_465003462/data/IN1k")
    parser.add_argument("--skew-classes", type=int, default=100)
    parser.add_argument("--skew-factor", type=int, default=10)
    parser.add_argument("--skew-seed", type=int, default=0)
    parser.add_argument(
        "--output-dir",
        default="/scratch/project_465003462/thalles/CAM/metadata",
        help="Directory on /scratch to save dataset validation summary and skew class ID lists.",
    )
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    multicrop = DataAugmentationDINO(
        global_crops_scale=(0.32, 1.0),
        local_crops_scale=(0.05, 0.32),
        local_crops_number=8,
        global_crops_size=224,
        local_crops_size=96,
    )

    summary: dict[str, object] = {}

    # 1. Balanced ImageNet-1K Train & Val
    ds_train = make_dataset(dataset_str=f"ImageNetQuix:split=TRAIN:root={args.root}", transform=multicrop)
    targets_train = ds_train.get_targets()
    assert len(ds_train) == 1_281_167, f"Expected 1,281,167 train samples, got {len(ds_train)}"
    train_counts = np.bincount(targets_train, minlength=1000)
    assert int((train_counts > 0).sum()) == 1000
    for idx in (0, len(ds_train) // 2, len(ds_train) - 1):
        crops, label = ds_train[idx]
        assert isinstance(crops, dict) and len(crops["global_crops"]) == 2 and len(crops["local_crops"]) == 8
        assert isinstance(label, int) and label == int(targets_train[idx])

    ds_val = make_dataset(dataset_str=f"ImageNetQuix:split=VAL:root={args.root}")
    targets_val = ds_val.get_targets()
    assert len(ds_val) == 50_000, f"Expected 50,000 val samples, got {len(ds_val)}"
    val_counts = np.bincount(targets_val, minlength=1000)
    assert int(val_counts.min()) == 50 and int(val_counts.max()) == 50
    for idx in (0, 25_000, 49_999):
        img, label = ds_val[idx]
        assert img.size[0] > 0 and isinstance(label, int) and label == int(targets_val[idx])

    summary["balanced_in1k"] = {
        "train_samples": len(ds_train),
        "val_samples": len(ds_val),
        "train_min_per_class": int(train_counts.min()),
        "train_max_per_class": int(train_counts.max()),
        "val_per_class": 50,
    }
    print("PASS: Balanced ImageNet-1K", summary["balanced_in1k"])

    # 2. ImageNet-LT Train & Val
    ds_lt_train = make_dataset(dataset_str=f"ImageNetLTQuix:split=TRAIN:root={args.root}", transform=multicrop)
    targets_lt = ds_lt_train.get_targets()
    assert len(ds_lt_train) == 115_846, f"Expected 115,846 LT train samples, got {len(ds_lt_train)}"
    lt_counts = np.bincount(targets_lt, minlength=1000)
    lt_groups = build_shot_class_groups(lt_counts, many_threshold=100, medium_threshold=20)
    for idx in (0, 50_000, len(ds_lt_train) - 1):
        crops, label = ds_lt_train[idx]
        assert isinstance(crops, dict) and len(crops["global_crops"]) == 2 and len(crops["local_crops"]) == 8
        assert isinstance(label, int) and label == int(targets_lt[idx])

    ds_lt_val = make_dataset(dataset_str=f"ImageNetLTQuix:split=VAL:root={args.root}")
    targets_lt_val = ds_lt_val.get_targets()
    assert len(ds_lt_val) == 20_000, f"Expected 20,000 LT val samples, got {len(ds_lt_val)}"
    lt_val_counts = np.bincount(targets_lt_val, minlength=1000)
    assert int(lt_val_counts.min()) == 20 and int(lt_val_counts.max()) == 20
    for idx in (0, 10_000, len(ds_lt_val) - 1):
        img, label = ds_lt_val[idx]
        assert img.size[0] > 0 and isinstance(label, int) and label == int(targets_lt_val[idx])

    summary["imagenet_lt"] = {
        "train_samples": len(ds_lt_train),
        "lt_val_samples": len(ds_lt_val),
        "num_classes": int((lt_counts > 0).sum()),
        "min_per_class": int(lt_counts.min()),
        "max_per_class": int(lt_counts.max()),
        "many_classes": len(lt_groups["many"]),
        "medium_classes": len(lt_groups["medium"]),
        "few_classes": len(lt_groups["few"]),
    }
    print("PASS: ImageNet-LT", summary["imagenet_lt"])

    # 3. Causal True Class-Based Frequency-Skewed ImageNet
    skew_str = (
        f"ImageNetQuix:split=TRAIN:root={args.root}"
        f":skew_classes={args.skew_classes}:skew_factor={args.skew_factor}:skew_seed={args.skew_seed}"
    )
    ds_skew = make_dataset(dataset_str=skew_str, transform=multicrop)
    targets_skew = ds_skew.get_targets()
    skew_counts = np.bincount(targets_skew, minlength=1000)
    skew_meta = ds_skew.get_skew_metadata()
    head_ids = skew_meta["head_class_ids"]
    tail_ids = skew_meta["tail_class_ids"]
    assert len(head_ids) == args.skew_classes and len(tail_ids) == 1000 - args.skew_classes

    # Verify exact per-class oversampling ratio vs balanced ImageNet-1K (proving true class-based skew!)
    for c in head_ids:
        assert int(skew_counts[c]) == int(train_counts[c]) * args.skew_factor, (
            f"Head class {c}: expected {train_counts[c] * args.skew_factor}, got {skew_counts[c]}"
        )
    for c in tail_ids:
        assert int(skew_counts[c]) == int(train_counts[c]), (
            f"Tail class {c}: expected {train_counts[c]}, got {skew_counts[c]}"
        )

    for idx in (0, len(ds_skew) // 2, len(ds_skew) - 1):
        crops, label = ds_skew[idx]
        assert isinstance(crops, dict) and len(crops["global_crops"]) == 2 and len(crops["local_crops"]) == 8
        assert isinstance(label, int) and label == int(targets_skew[idx])

    skew_meta_path = out_dir / f"in1k_skew{args.skew_classes}_x{args.skew_factor}_seed{args.skew_seed}.json"
    ds_skew.save_skew_metadata(skew_meta_path)

    head_share = float(skew_counts[head_ids].sum()) / float(len(ds_skew))
    summary["frequency_skewed_in1k"] = {
        "train_samples": len(ds_skew),
        "skew_classes": args.skew_classes,
        "skew_factor": args.skew_factor,
        "skew_seed": args.skew_seed,
        "head_sample_share": round(head_share, 4),
        "tail_sample_share": round(1.0 - head_share, 4),
        "metadata_path": str(skew_meta_path),
    }
    print("PASS: Frequency-Skewed ImageNet", summary["frequency_skewed_in1k"])

    summary_path = out_dir / "nonuniform_dataset_validation.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Saved validation summary to {summary_path}")


if __name__ == "__main__":
    main()
