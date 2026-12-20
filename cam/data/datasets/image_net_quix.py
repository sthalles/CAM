"""QuixDataset-backed ImageNet loader for LUMI sharded tar storage (IN1k, ImageNet-LT, and skewed splits)."""

import logging
import os
from enum import Enum
from typing import Callable, Optional

import torch
from torch.utils.data import Dataset

logger = logging.getLogger("cam")


class _Split(Enum):
    TRAIN = "train"
    VAL = "val"


class ImageNetQuix(Dataset):
    """Wraps `quixdata.QuixDataset` to match CAM's `(transformed_image, class_target)` interface.

    Supports:
    - Standard ImageNet-1K (`index=train.idx.json` / `val.idx.json`)
    - ImageNet-LT (`index=lt_train.json` / `lt_val.json`)
    - Controlled Frequency-Skewed ImageNet via optional `skew_classes` & `skew_factor`
      (oversampling a deterministic class subset in memory without duplicating disk shards)
    """

    Split = _Split

    def __init__(
        self,
        *,
        split: "_Split",
        root: str,
        extra: Optional[str] = None,
        index: Optional[str] = None,
        skew_classes: int = 0,
        skew_factor: int = 1,
        transforms: Optional[Callable] = None,
        transform: Optional[Callable] = None,
        target_transform: Optional[Callable] = None,
    ) -> None:
        del extra  # Accepted for backward compatibility with ImageNet config strings.
        from quixdata import QuixDataset

        self.split = split
        self.root = os.path.normpath(root)
        self.transform = transform
        self.target_transform = target_transform
        self.transforms = transforms

        dataset_name = os.path.basename(self.root)
        loc_dir = os.path.dirname(self.root)
        is_train = split == _Split.TRAIN

        train_idx_fname = index if (is_train and index) else "train.idx.json"
        val_idx_fname = index if ((not is_train) and index) else "val.idx.json"

        self.quix = QuixDataset(
            dataset=dataset_name,
            loc=loc_dir,
            train=is_train,
            override_extensions=("jpg", "cls"),
            train_idx_fname=train_idx_fname,
            val_idx_fname=val_idx_fname,
        )

        self._sample_indices: Optional[torch.Tensor] = None
        if is_train and skew_classes > 0 and skew_factor > 1:
            self._build_skewed_indices(skew_classes=int(skew_classes), skew_factor=int(skew_factor))

    def _build_skewed_indices(self, skew_classes: int, skew_factor: int) -> None:
        """Causal intervention: oversample the first `skew_classes` shards/entries deterministically.

        Note: Reads class labels via shard offsets once if label lookup is needed; to stay
        fast on 1.28M tar images, we oversample the first `skew_classes` / 1000 fraction of
        sorted tar entries (tar shards in IN1k are ordered by synset class).
        """
        n = len(self.quix)
        cutoff = max(1, int(n * (skew_classes / 1000.0)))
        head = torch.arange(0, cutoff, dtype=torch.long).repeat(skew_factor)
        tail = torch.arange(cutoff, n, dtype=torch.long)
        self._sample_indices = torch.cat([head, tail], dim=0)
        logger.info(
            "ImageNetQuix frequency-skew enabled: head=%d (x%d), tail=%d -> total=%d",
            cutoff,
            skew_factor,
            n - cutoff,
            len(self._sample_indices),
        )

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
        else:
            if self.transform is not None:
                image = self.transform(image)
            if self.target_transform is not None:
                target = self.target_transform(target)

        return image, target
