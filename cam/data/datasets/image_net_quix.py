"""QuixDataset-backed ImageNet loader for LUMI sharded tar storage (IN1k, ImageNet-LT, and skewed splits)."""

import json
import logging
import os
import random
import tarfile
from collections import defaultdict
from collections.abc import Callable, Sequence
from enum import Enum
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
import torch
from torch.utils.data import Dataset
from torchvision.datasets.vision import StandardTransform

logger = logging.getLogger("cam")

ShardIndex = dict[str, dict[str, dict[str, int]]]


class _QuixEntry(NamedTuple):
    sample_key: str
    shard_name: str
    cls_offset: int


class _Split(Enum):
    TRAIN = "train"
    VAL = "val"


def _load_json(path: str | Path) -> Any:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def map_sample_keys_to_class_ids(sample_keys: Sequence[str], root: str | Path) -> np.ndarray | None:
    """Map `<synset>_<id>` sample keys to int64 class IDs via `<root>/synset_match.json`.

    Returns `None` if `synset_match.json` is absent or any sample key does not start with a known synset.
    """
    synset_path = Path(root) / "synset_match.json"
    if not synset_path.is_file():
        return None
    synset_list = _load_json(synset_path)
    if not isinstance(synset_list, list):
        return None
    synset_to_idx = {str(s): i for i, s in enumerate(synset_list)}
    mapped: list[int] = []
    for name in sample_keys:
        syn = str(name).split("_", 1)[0]
        cls_id = synset_to_idx.get(syn)
        if cls_id is None:
            return None
        mapped.append(cls_id)
    return np.asarray(mapped, dtype=np.int64)


def _ordered_quix_entries(shard_index: ShardIndex) -> list[_QuixEntry]:
    """Return entries in exact QuixDataset deterministic offset order."""
    shard_keys = sorted(shard_index.keys())
    records: list[tuple[int, int, _QuixEntry]] = []
    for shard_idx, shard_name in enumerate(shard_keys):
        shard_exts = shard_index[shard_name]
        if ".jpg" not in shard_exts or ".cls" not in shard_exts:
            continue
        jpg_map = shard_exts[".jpg"]
        cls_map = shard_exts[".cls"]
        for name in set(jpg_map).intersection(cls_map):
            jpg_off = jpg_map[name]
            cls_off = cls_map[name]
            records.append((shard_idx, min(jpg_off, cls_off), _QuixEntry(name, shard_name, cls_off)))
    records.sort(key=lambda r: (r[0], r[1]))
    return [r[2] for r in records]


def _index_contains_any(shard_index: ShardIndex, keys: set[str]) -> bool:
    for shard_exts in shard_index.values():
        jpg_map = shard_exts.get(".jpg")
        if jpg_map is not None and any(k in jpg_map for k in keys):
            return True
    return False


class ImageNetQuix(Dataset):
    """Wraps `quixdata.QuixDataset` to match CAM's `(transformed_image, class_target)` interface.

    Supports:
    - Standard ImageNet-1K (`index=train.idx.json` / `val.idx.json`)
    - ImageNet-LT sample-key lists (`index=lt_train.json` / `lt_val.json`)
    - Controlled true class-based Frequency-Skewed ImageNet via `skew_classes`, `skew_factor`, `skew_seed`
      (oversampling a deterministic class subset in memory without duplicating disk shards)
    """

    Split = _Split

    def __init__(
        self,
        *,
        split: "_Split",
        root: str,
        extra: str | None = None,
        index: str | None = None,
        skew_classes: int = 0,
        skew_factor: int = 1,
        skew_seed: int = 0,
        transforms: Callable | None = None,
        transform: Callable | None = None,
        target_transform: Callable | None = None,
    ) -> None:
        del extra  # Accepted for backward compatibility with ImageNet config strings.
        from quixdata import QuixDataset

        self.split = split
        self.root = os.path.normpath(root)
        self.transform = transform
        self.target_transform = target_transform
        self.transforms = (
            transforms if transforms is not None else StandardTransform(transform, target_transform)
        )
        self.skew_classes = int(skew_classes)
        self.skew_factor = int(skew_factor)
        self.skew_seed = int(skew_seed)
        self.head_class_ids: list[int] = []
        self.tail_class_ids: list[int] = []

        if self.skew_classes < 0:
            raise ValueError(f"skew_classes must be >= 0, got {self.skew_classes}")
        if self.skew_factor < 1:
            raise ValueError(f"skew_factor must be >= 1, got {self.skew_factor}")

        dataset_name = os.path.basename(self.root)
        loc_dir = os.path.dirname(self.root)
        is_train = split == _Split.TRAIN

        # Detect whether `index` is a sample-key list (e.g. lt_train.json / lt_val.json) vs a tar offset dict.
        subset_fname: str | None = None
        tar_index_fname: str | None = index
        subset_keys: list[str] | None = None
        if index is not None:
            index_path = os.path.join(self.root, index)
            if os.path.isfile(index_path):
                loaded_index = _load_json(index_path)
                if isinstance(loaded_index, list):
                    subset_fname = index
                    subset_keys = [str(k) for k in loaded_index]
                    tar_index_fname = None

        self.subset = subset_fname
        quix_is_train = is_train
        resolved_tar_index = tar_index_fname or ("train.idx.json" if quix_is_train else "val.idx.json")
        shard_index: ShardIndex = _load_json(os.path.join(self.root, resolved_tar_index))

        # ImageNet-LT val keys (lt_val.json) come from train shards rather than val_0000.tar.
        if subset_keys is not None and not quix_is_train and not _index_contains_any(shard_index, set(subset_keys)):
            train_shard_index: ShardIndex = _load_json(os.path.join(self.root, "train.idx.json"))
            if _index_contains_any(train_shard_index, set(subset_keys)):
                quix_is_train = True
                resolved_tar_index = "train.idx.json"
                shard_index = train_shard_index

        train_idx_fname = resolved_tar_index if quix_is_train else "train.idx.json"
        val_idx_fname = resolved_tar_index if not quix_is_train else "val.idx.json"

        self.quix = QuixDataset(
            dataset=dataset_name,
            loc=loc_dir,
            train=quix_is_train,
            override_extensions=("jpg", "cls"),
            train_idx_fname=train_idx_fname,
            val_idx_fname=val_idx_fname,
        )

        self._entries = _ordered_quix_entries(shard_index)
        if len(self._entries) != len(self.quix):
            raise RuntimeError(
                f"Quix index entry mismatch for {resolved_tar_index}: "
                f"parsed {len(self._entries)} entries vs QuixDataset len {len(self.quix)}"
            )

        self._base_targets: np.ndarray | None = None
        self._cached_targets: np.ndarray | None = None
        self._sample_indices: torch.Tensor | None = None

        if subset_keys is not None:
            subset_set = set(subset_keys)
            matched = [i for i, entry in enumerate(self._entries) if entry.sample_key in subset_set]
            if len(matched) != len(subset_set):
                missing = len(subset_set) - len(matched)
                raise ValueError(
                    f"Subset {subset_fname!r} has {missing} keys not found in {resolved_tar_index}"
                )
            self._sample_indices = torch.tensor(matched, dtype=torch.long)
            logger.info(
                "ImageNetQuix subset %s applied (%s): %d / %d samples",
                subset_fname,
                resolved_tar_index,
                len(matched),
                len(self.quix),
            )

        if is_train and self.skew_classes > 0 and self.skew_factor > 1:
            self._build_skewed_indices(
                skew_classes=self.skew_classes,
                skew_factor=self.skew_factor,
                skew_seed=self.skew_seed,
            )

        # Free the 1.28M-entry NamedTuple list before DataLoader forks workers to prevent
        # multi-GB copy-on-write RSS bloat (resolve compact int64 targets first if synset_match exists).
        if self._base_targets is None and (Path(self.root) / "synset_match.json").is_file():
            self._resolve_base_targets()
        if self._base_targets is not None:
            self._entries = []

    def _resolve_base_targets(self) -> np.ndarray:
        """Return int64 class IDs for every sample in the underlying QuixDataset without decoding JPEGs."""
        if self._base_targets is not None:
            return self._base_targets

        mapped = map_sample_keys_to_class_ids([e.sample_key for e in self._entries], self.root)
        if mapped is not None:
            self._base_targets = mapped
            return self._base_targets

        # Fallback (e.g. val.idx.json with ILSVRC2012_val_* keys): read tiny `.cls` payloads sequentially per shard.
        targets = np.empty(len(self._entries), dtype=np.int64)
        by_shard: dict[str, list[tuple[int, int]]] = defaultdict(list)
        for entry_idx, entry in enumerate(self._entries):
            by_shard[entry.shard_name].append((entry.cls_offset, entry_idx))

        for shard_name, items in by_shard.items():
            items.sort(key=lambda x: x[0])
            shard_path = os.path.join(self.root, shard_name)
            with tarfile.open(shard_path, "r") as tar:
                for cls_offset, entry_idx in items:
                    assert tar.fileobj is not None
                    tar.fileobj.seek(cls_offset)
                    member = tarfile.TarInfo.fromtarfile(tar)
                    extracted = tar.extractfile(member)
                    assert extracted is not None
                    targets[entry_idx] = int(extracted.read().decode("utf-8").strip())

        self._base_targets = targets
        return self._base_targets

    def get_targets(self) -> np.ndarray:
        """Return int64 class targets aligned with dataset indexing (fast, no JPEG decoding)."""
        if self._cached_targets is not None:
            return self._cached_targets.copy()
        base_targets = self._resolve_base_targets()
        if self._sample_indices is not None:
            self._cached_targets = base_targets[self._sample_indices.numpy()]
        else:
            self._cached_targets = base_targets
        return self._cached_targets.copy()

    def _build_skewed_indices(self, skew_classes: int, skew_factor: int, skew_seed: int) -> None:
        """Causal intervention: deterministically oversample `skew_classes` true classes by `skew_factor`x."""
        base_targets = self._resolve_base_targets()
        if self._sample_indices is not None:
            active_indices = self._sample_indices.numpy()
        else:
            active_indices = np.arange(len(self.quix), dtype=np.int64)

        active_targets = base_targets[active_indices]
        all_classes = sorted(int(c) for c in np.unique(active_targets))
        if skew_classes > len(all_classes):
            raise ValueError(
                f"skew_classes={skew_classes} exceeds available classes ({len(all_classes)})"
            )

        rng = random.Random(skew_seed)
        head_class_ids = sorted(rng.sample(all_classes, skew_classes))
        head_set = set(head_class_ids)
        tail_class_ids = [c for c in all_classes if c not in head_set]

        is_head = np.isin(active_targets, head_class_ids)
        head_base_idx = active_indices[is_head]
        tail_base_idx = active_indices[~is_head]

        head_tensor = torch.as_tensor(head_base_idx, dtype=torch.long).repeat(skew_factor)
        tail_tensor = torch.as_tensor(tail_base_idx, dtype=torch.long)
        self._sample_indices = torch.cat([head_tensor, tail_tensor], dim=0)
        self._cached_targets = base_targets[self._sample_indices.numpy()]
        self.head_class_ids = head_class_ids
        self.tail_class_ids = tail_class_ids

        logger.info(
            "ImageNetQuix true class-based frequency-skew enabled (seed=%d): "
            "%d head classes (%d imgs x%d = %d), %d tail classes (%d imgs x1) -> total=%d",
            skew_seed,
            len(head_class_ids),
            len(head_base_idx),
            skew_factor,
            int(head_tensor.numel()),
            len(tail_class_ids),
            len(tail_base_idx),
            len(self._sample_indices),
        )

    def get_skew_metadata(self) -> dict[str, Any]:
        """Return exact head/tail class ID lists and class counts for downstream slot-share analysis."""
        targets = self.get_targets()
        unique_classes, counts = np.unique(targets, return_counts=True)
        class_counts = {str(int(c)): int(cnt) for c, cnt in zip(unique_classes, counts)}
        return {
            "split": self.split.value,
            "root": self.root,
            "subset": self.subset,
            "skew_classes": self.skew_classes,
            "skew_factor": self.skew_factor,
            "skew_seed": self.skew_seed,
            "num_classes": int(len(unique_classes)),
            "num_samples": len(self),
            "head_class_ids": list(self.head_class_ids),
            "tail_class_ids": list(self.tail_class_ids),
            "class_counts": class_counts,
            "class_groups": {
                "head": list(self.head_class_ids),
                "tail": list(self.tail_class_ids),
            },
        }

    def save_skew_metadata(self, path: str | os.PathLike[str]) -> Path:
        """Persist exact head/tail class IDs and class-frequency metadata as JSON."""
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(self.get_skew_metadata(), indent=2) + "\n", encoding="utf-8")
        return out_path

    def __len__(self) -> int:
        if self._sample_indices is not None:
            return int(self._sample_indices.numel())
        return len(self.quix)

    def __getitem__(self, index: int):
        real_idx = int(self._sample_indices[index].item()) if self._sample_indices is not None else index
        image, target = self.quix[real_idx]
        target = int(target)

        if self.transforms is not None:
            image, target = self.transforms(image, target)

        return image, target
