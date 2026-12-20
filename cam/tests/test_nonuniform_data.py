"""Behavioral tests for ImageNetQuix: balanced, ImageNet-LT, and true class-based Frequency-Skewed regimes."""

import io
import json
import random
import sys
import tarfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from cam.data.loaders import make_dataset
from cam.eval.data import get_labels, get_num_classes


def _write_tar_shard(tar_path: Path, samples: list[tuple[str, int]]) -> dict[str, dict[str, int]]:
    """Write real JPEG + CLS tar members and return Quix-format shard offset index."""
    jpg_offsets: dict[str, int] = {}
    cls_offsets: dict[str, int] = {}
    with tarfile.open(tar_path, "w") as tar:
        for sample_key, label in samples:
            img = Image.new("RGB", (8, 8), color=(label * 23 % 256, label * 53 % 256, label * 97 % 256))
            jpg_buf = io.BytesIO()
            img.save(jpg_buf, format="JPEG")
            jpg_bytes = jpg_buf.getvalue()

            jpg_info = tarfile.TarInfo(name=f"{sample_key}.jpg")
            jpg_info.size = len(jpg_bytes)
            jpg_offsets[sample_key] = tar.fileobj.tell()
            tar.addfile(jpg_info, io.BytesIO(jpg_bytes))

            cls_bytes = f"{label}\n".encode("ascii")
            cls_info = tarfile.TarInfo(name=f"{sample_key}.cls")
            cls_info.size = len(cls_bytes)
            cls_offsets[sample_key] = tar.fileobj.tell()
            tar.addfile(cls_info, io.BytesIO(cls_bytes))
    return {".jpg": jpg_offsets, ".cls": cls_offsets}


def _make_synthetic_quix_in1k(tmp_path: Path, num_classes: int = 10, per_class_train: int = 6) -> Path:
    """Create a realistic shuffled synthetic Quix ImageNet directory matching LUMI IN1k layout."""
    root = tmp_path / "IN1k"
    root.mkdir(parents=True, exist_ok=True)

    synsets = [f"n{10000000 + c}" for c in range(num_classes)]
    (root / "synset_match.json").write_text(json.dumps(synsets), encoding="utf-8")
    (root / "config.json").write_text(
        json.dumps(
            {
                "train": "/train_{0000..0001}.tar",
                "val": "/val_{0000..0000}.tar",
                "extensions": ["jpg", "cls"],
                "metadata": {"name": "synthetic_in1k"},
            }
        ),
        encoding="utf-8",
    )

    # Shuffle train samples across classes to mirror real LUMI IN1k (NOT synset-sorted!).
    train_samples: list[tuple[str, int]] = []
    for c in range(num_classes):
        for i in range(per_class_train):
            train_samples.append((f"{synsets[c]}_{i}", c))
    rng = random.Random(123)
    rng.shuffle(train_samples)

    mid = len(train_samples) // 2
    train_idx = {
        "train_0000.tar": _write_tar_shard(root / "train_0000.tar", train_samples[:mid]),
        "train_0001.tar": _write_tar_shard(root / "train_0001.tar", train_samples[mid:]),
    }
    (root / "train.idx.json").write_text(json.dumps(train_idx), encoding="utf-8")

    # Val split uses ILSVRC2012_val_* keys (no synset prefix, matching real LUMI IN1k).
    val_samples = [(f"ILSVRC2012_val_{i + 1:08d}", i % num_classes) for i in range(num_classes * 2)]
    val_idx = {"val_0000.tar": _write_tar_shard(root / "val_0000.tar", val_samples)}
    (root / "val.idx.json").write_text(json.dumps(val_idx), encoding="utf-8")

    # ImageNet-LT style JSON lists of sample keys referencing train shards.
    # Classes 0..2: 5 samples, classes 3..6: 3 samples, classes 7..9: 1 sample -> 15 + 12 + 3 = 30
    lt_train_keys: list[str] = []
    for c in range(num_classes):
        keep = 5 if c < 3 else (3 if c < 7 else 1)
        for i in range(keep):
            lt_train_keys.append(f"{synsets[c]}_{i}")
    (root / "lt_train.json").write_text(json.dumps(lt_train_keys), encoding="utf-8")

    # lt_val.json: 2 images per class from train shards (like real LUMI IN1k lt_val.json)
    lt_val_keys = [f"{synsets[c]}_{i}" for c in range(num_classes) for i in range(2)]
    (root / "lt_val.json").write_text(json.dumps(lt_val_keys), encoding="utf-8")

    return root


def test_balanced_imagenet_quix_train_and_val_targets_match_items(tmp_path: Path):
    """Balanced train/val ImageNetQuix returns valid (PIL, int) samples and fast exact get_targets()."""
    root = _make_synthetic_quix_in1k(tmp_path, num_classes=10, per_class_train=6)

    ds_train = make_dataset(dataset_str=f"ImageNetQuix:split=TRAIN:root={root}")
    assert len(ds_train) == 60
    targets_train = ds_train.get_targets()
    assert targets_train.shape == (60,)
    assert np.bincount(targets_train, minlength=10).tolist() == [6] * 10
    for idx in (0, 17, 59):
        img, lbl = ds_train[idx]
        assert isinstance(img, Image.Image)
        assert isinstance(lbl, int)
        assert lbl == int(targets_train[idx])

    ds_val = make_dataset(dataset_str=f"ImageNetQuix:split=VAL:root={root}")
    assert len(ds_val) == 20
    targets_val = ds_val.get_targets()
    assert targets_val.shape == (20,)
    assert np.bincount(targets_val, minlength=10).tolist() == [2] * 10
    for idx in (0, 9, 19):
        img, lbl = ds_val[idx]
        assert isinstance(img, Image.Image)
        assert lbl == int(targets_val[idx])


def test_imagenet_lt_quix_filters_sample_key_lists(tmp_path: Path):
    """ImageNetLTQuix filters train.idx.json using lt_train.json and lt_val.json sample-key lists."""
    root = _make_synthetic_quix_in1k(tmp_path, num_classes=10, per_class_train=6)

    ds_lt_train = make_dataset(dataset_str=f"ImageNetLTQuix:split=TRAIN:root={root}")
    assert len(ds_lt_train) == 30
    targets = ds_lt_train.get_targets()
    counts = np.bincount(targets, minlength=10).tolist()
    assert counts == [5, 5, 5, 3, 3, 3, 3, 1, 1, 1]
    for i in range(len(ds_lt_train)):
        img, lbl = ds_lt_train[i]
        assert isinstance(img, Image.Image)
        assert lbl == int(targets[i])

    # lt_val.json keys also reside in train shards and must resolve cleanly under split=VAL
    ds_lt_val = make_dataset(dataset_str=f"ImageNetLTQuix:split=VAL:root={root}")
    assert len(ds_lt_val) == 20
    val_targets = ds_lt_val.get_targets()
    assert np.bincount(val_targets, minlength=10).tolist() == [2] * 10
    img, lbl = ds_lt_val[0]
    assert isinstance(img, Image.Image)
    assert lbl == int(val_targets[0])


def test_frequency_skewed_imagenet_oversamples_true_classes_deterministically(tmp_path: Path):
    """Frequency-Skewed ImageNet oversamples exact head classes by skew_factor even on shuffled shards."""
    root = _make_synthetic_quix_in1k(tmp_path, num_classes=10, per_class_train=6)

    ds_a = make_dataset(
        dataset_str=f"ImageNetQuix:split=TRAIN:root={root}:skew_classes=3:skew_factor=5:skew_seed=7"
    )
    ds_b = make_dataset(
        dataset_str=f"ImageNetQuix:split=TRAIN:root={root}:skew_classes=3:skew_factor=5:skew_seed=7"
    )
    meta = ds_a.get_skew_metadata()
    assert meta["head_class_ids"] == ds_b.get_skew_metadata()["head_class_ids"]
    assert len(meta["head_class_ids"]) == 3
    assert len(meta["tail_class_ids"]) == 7
    assert set(meta["head_class_ids"]).isdisjoint(meta["tail_class_ids"])
    assert set(meta["head_class_ids"]) | set(meta["tail_class_ids"]) == set(range(10))

    # 3 head classes * 6 images * 5x = 90; 7 tail classes * 6 images * 1x = 42 -> 132 total
    assert len(ds_a) == 132
    targets = ds_a.get_targets()
    counts = np.bincount(targets, minlength=10)
    for c in meta["head_class_ids"]:
        assert int(counts[c]) == 30, f"Head class {c} should have 6*5=30 samples, got {counts[c]}"
    for c in meta["tail_class_ids"]:
        assert int(counts[c]) == 6, f"Tail class {c} should have 6*1=6 samples, got {counts[c]}"

    # Verify actual __getitem__ labels match targets across head & tail slices
    actual_counts = np.zeros(10, dtype=np.int64)
    for i in range(len(ds_a)):
        _, lbl = ds_a[i]
        assert lbl == int(targets[i])
        actual_counts[lbl] += 1
    assert np.array_equal(actual_counts, counts)

    # Verify metadata serialization for downstream slot-share analysis
    meta_path = tmp_path / "artifacts" / "skew_meta.json"
    saved = ds_a.save_skew_metadata(meta_path)
    assert saved == meta_path and meta_path.is_file()
    loaded = json.loads(meta_path.read_text(encoding="utf-8"))
    assert loaded["head_class_ids"] == meta["head_class_ids"]
    assert loaded["tail_class_ids"] == meta["tail_class_ids"]
    assert loaded["class_groups"] == {"head": meta["head_class_ids"], "tail": meta["tail_class_ids"]}


def test_multicrop_transform_compatibility_with_imagenet_quix(tmp_path: Path):
    """ImageNetQuix with a multi-crop transform yields (dict[str, Tensor], int)."""
    root = _make_synthetic_quix_in1k(tmp_path, num_classes=10, per_class_train=6)

    def dummy_multicrop(img: Image.Image) -> dict[str, list[torch.Tensor]]:
        arr = torch.from_numpy(np.array(img, dtype=np.float32)).permute(2, 0, 1)
        return {"global_crops": [arr, arr], "local_crops": [arr]}

    ds = make_dataset(
        dataset_str=f"ImageNetLTQuix:split=TRAIN:root={root}",
        transform=dummy_multicrop,
    )
    sample, label = ds[0]
    assert isinstance(sample, dict) and "global_crops" in sample and len(sample["global_crops"]) == 2
    assert isinstance(label, int)
    # Regression test: cam.eval.data.get_num_classes / get_labels requires StandardTransform compatibility
    assert get_num_classes(ds) == 10
    assert len(get_labels(ds)) == 30
