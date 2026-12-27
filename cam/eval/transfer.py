"""Frozen-feature multi-dataset Transfer Learning evaluator (logistic regression over CLS features).

Resolves the prior IEEE TIP Table IV vs. Section V-D mismatch by locking the exact 8 Table IV
datasets (`cub200`, `aircraft`, `caltech101`, `pets`, `dtd`, `food101`, `flowers102`, `cars`)
as `DEFAULT_TRANSFER_DATASETS`, while also supporting optional `sun397`.
"""

import argparse
import csv
import json
import logging
from pathlib import Path
from typing import Callable, Dict, List, Sequence, Tuple

import numpy as np
import torch
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedShuffleSplit
from torch.utils.data import Dataset
from torchvision import datasets as tv_datasets
from torchvision.transforms import Compose, Lambda

from cam.data.transforms import make_classification_eval_transform
from cam.eval.retrieval import FrozenCLSExtractor, l2_normalize_rows
from cam.eval.setup import ModelConfig, load_model_and_context
from cam.run.init import job_context

logger = logging.getLogger("cam")

DEFAULT_TRANSFER_DATASETS: Tuple[str, ...] = (
    "cub200",
    "aircraft",
    "caltech101",
    "pets",
    "dtd",
    "food101",
    "flowers102",
    "cars",
)
DEFAULT_C_GRID: Tuple[float, ...] = tuple(float(c) for c in np.logspace(-4, 4, 17))


def _ensure_rgb(img: Image.Image) -> Image.Image:
    """Converts grayscale/RGBA PIL images (e.g., Caltech-101) to 3-channel RGB."""
    return img.convert("RGB") if img.mode != "RGB" else img


def make_transfer_eval_transform(resize_size: int = 256, crop_size: int = 224) -> Compose:
    """RGB-safe evaluation transform for multi-dataset transfer benchmarks."""
    return Compose(
        [
            Lambda(_ensure_rgb),
            make_classification_eval_transform(resize_size=resize_size, crop_size=crop_size),
        ]
    )


def _mean_per_class_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    classes = np.unique(y_true)
    per_cls = [(y_pred[y_true == c] == c).mean() for c in classes]
    return float(np.mean(per_cls) * 100.0)


def evaluate_linear_transfer_from_features(
    train_feats: np.ndarray,
    train_labels: np.ndarray,
    test_feats: np.ndarray,
    test_labels: np.ndarray,
    c_values: Sequence[float] = DEFAULT_C_GRID,
    max_iter: int = 500,
    seed: int = 0,
) -> Dict[str, float]:
    """Tunes L2-regularized multinomial logistic regression on a stratified 20% val split and evaluates on test."""
    x_tr = l2_normalize_rows(train_feats, np.float64)
    y_tr = train_labels.astype(np.int64)
    x_te = l2_normalize_rows(test_feats, np.float64)
    y_te = test_labels.astype(np.int64)

    best_c = float(c_values[0])
    if len(c_values) > 1 and len(np.unique(y_tr)) >= 2:
        counts = np.bincount(y_tr)
        min_count = int(counts[counts > 0].min())
        if min_count >= 2:
            splitter = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=seed)
            sub_tr_idx, sub_val_idx = next(splitter.split(x_tr, y_tr))
            best_val = -1.0
            for c_val in c_values:
                clf = LogisticRegression(C=float(c_val), max_iter=max_iter, random_state=seed)
                clf.fit(x_tr[sub_tr_idx], y_tr[sub_tr_idx])
                val_acc = float((clf.predict(x_tr[sub_val_idx]) == y_tr[sub_val_idx]).mean())
                if val_acc > best_val:
                    best_val = val_acc
                    best_c = float(c_val)

    final_clf = LogisticRegression(C=best_c, max_iter=max_iter, random_state=seed)
    final_clf.fit(x_tr, y_tr)
    preds = final_clf.predict(x_te)
    top1 = float((preds == y_te).mean() * 100.0)
    mpc = _mean_per_class_accuracy(y_te, preds)
    return {"top1": top1, "mean_per_class": mpc, "best_C": best_c}


class _CUB200Dataset(Dataset):
    """Standard CUB-200-2011 loader from `<root>/CUB_200_2011`."""

    def __init__(self, root: Path, train: bool, transform) -> None:
        self.root = root
        self.transform = transform
        images_txt = (root / "images.txt").read_text(encoding="utf-8").splitlines()
        labels_txt = (root / "image_class_labels.txt").read_text(encoding="utf-8").splitlines()
        splits_txt = (root / "train_test_split.txt").read_text(encoding="utf-8").splitlines()
        self.samples: List[Tuple[Path, int]] = []
        for img_l, lab_l, spl_l in zip(images_txt, labels_txt, splits_txt):
            rel = img_l.split()[1]
            cls_id = int(lab_l.split()[1]) - 1
            is_tr = int(spl_l.split()[1]) == 1
            if is_tr == train:
                self.samples.append((root / "images" / rel, cls_id))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        path, label = self.samples[idx]
        return self.transform(Image.open(path).convert("RGB")), label


class _StanfordCarsDataset(Dataset):
    """Stanford Cars loader supporting nested Kaggle-style `cars_{train,test}/cars_{train,test}` layouts."""

    def __init__(self, root: Path, train: bool, transform) -> None:
        import scipy.io as sio

        self.transform = transform
        split = "train" if train else "test"
        ann_name = "cars_train_annos.mat" if train else "cars_test_annos_withlabels.mat"
        ann_path = root / "devkit" / ann_name
        if not ann_path.exists():
            raise FileNotFoundError(f"Missing Stanford Cars annotation file: {ann_path}")

        nested_dir = root / f"cars_{split}" / f"cars_{split}"
        flat_dir = root / f"cars_{split}"
        img_dir = nested_dir if nested_dir.is_dir() else flat_dir
        if not img_dir.is_dir():
            raise FileNotFoundError(f"Missing Stanford Cars image directory: {img_dir}")

        annos = sio.loadmat(str(ann_path))["annotations"][0]
        self.samples: List[Tuple[Path, int]] = [
            (img_dir / str(row["fname"][0]), int(row["class"][0, 0]) - 1) for row in annos
        ]

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        path, label = self.samples[idx]
        return self.transform(Image.open(path).convert("RGB")), label


def _load_stanford_cars(data_root: Path, transform) -> Tuple[Dataset, Dataset]:
    try:
        return (
            tv_datasets.StanfordCars(str(data_root), split="train", transform=transform, download=False),
            tv_datasets.StanfordCars(str(data_root), split="test", transform=transform, download=False),
        )
    except (FileNotFoundError, RuntimeError):
        cars_root = data_root / "stanford_cars"
        return (
            _StanfordCarsDataset(cars_root, train=True, transform=transform),
            _StanfordCarsDataset(cars_root, train=False, transform=transform),
        )


def _load_caltech101(data_root: Path, transform) -> Tuple[Dataset, Dataset]:
    tr_dir = data_root / "caltech101" / "train"
    te_dir = data_root / "caltech101" / "test"
    if tr_dir.exists() and te_dir.exists():
        return (
            tv_datasets.ImageFolder(str(tr_dir), transform=transform),
            tv_datasets.ImageFolder(str(te_dir), transform=transform),
        )
    full = tv_datasets.Caltech101(str(data_root), transform=transform, download=False)
    rng = np.random.default_rng(0)
    targets = np.array(full.y)
    tr_idx, te_idx = [], []
    for cls in np.unique(targets):
        idx = np.where(targets == cls)[0]
        rng.shuffle(idx)
        k = min(30, max(1, len(idx) // 2))
        tr_idx.extend(idx[:k].tolist())
        te_idx.extend(idx[k:].tolist())
    return torch.utils.data.Subset(full, tr_idx), torch.utils.data.Subset(full, te_idx)


_TRANSFER_LOADERS: Dict[str, Callable[[Path, Compose], Tuple[Dataset, Dataset]]] = {
    "cub200": lambda r, t: (_CUB200Dataset(r / "CUB_200_2011", True, t), _CUB200Dataset(r / "CUB_200_2011", False, t)),
    "aircraft": lambda r, t: (
        tv_datasets.FGVCAircraft(str(r), split="trainval", transform=t, download=False),
        tv_datasets.FGVCAircraft(str(r), split="test", transform=t, download=False),
    ),
    "caltech101": _load_caltech101,
    "pets": lambda r, t: (
        tv_datasets.OxfordIIITPet(str(r), split="trainval", transform=t, download=False),
        tv_datasets.OxfordIIITPet(str(r), split="test", transform=t, download=False),
    ),
    "dtd": lambda r, t: (
        torch.utils.data.ConcatDataset(
            [
                tv_datasets.DTD(str(r), split="train", transform=t, download=False),
                tv_datasets.DTD(str(r), split="val", transform=t, download=False),
            ]
        ),
        tv_datasets.DTD(str(r), split="test", transform=t, download=False),
    ),
    "food101": lambda r, t: (
        tv_datasets.Food101(str(r), split="train", transform=t, download=False),
        tv_datasets.Food101(str(r), split="test", transform=t, download=False),
    ),
    "flowers102": lambda r, t: (
        torch.utils.data.ConcatDataset(
            [
                tv_datasets.Flowers102(str(r), split="train", transform=t, download=False),
                tv_datasets.Flowers102(str(r), split="val", transform=t, download=False),
            ]
        ),
        tv_datasets.Flowers102(str(r), split="test", transform=t, download=False),
    ),
    "cars": _load_stanford_cars,
    "sun397": lambda r, t: (
        tv_datasets.ImageFolder(str(r / "SUN397" / "train"), transform=t),
        tv_datasets.ImageFolder(str(r / "SUN397" / "test"), transform=t),
    ),
}
SUPPORTED_TRANSFER_DATASETS: Tuple[str, ...] = tuple(_TRANSFER_LOADERS.keys())


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser("Frozen Multi-Dataset Transfer Learning Evaluation")
    parser.add_argument("--config-file", required=True)
    parser.add_argument("--pretrained-weights", required=True)
    parser.add_argument("--data-root", required=True, help="Root containing staged transfer datasets")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--datasets", nargs="+", default=list(DEFAULT_TRANSFER_DATASETS))
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    with job_context(output_dir=str(out_dir)):
        backbone, ctx = load_model_and_context(
            ModelConfig(config_file=args.config_file, pretrained_weights=args.pretrained_weights),
            output_dir=str(out_dir),
        )
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        extractor = FrozenCLSExtractor(
            backbone=backbone,
            autocast_dtype=ctx["autocast_dtype"],
            device=device,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
        )
        transform = make_transfer_eval_transform(resize_size=256, crop_size=224)
        root = Path(args.data_root)

        rows: List[Dict[str, object]] = []
        top1_scores: List[float] = []
        mpc_scores: List[float] = []
        for ds_name in args.datasets:
            loader_fn = _TRANSFER_LOADERS.get(ds_name)
            if loader_fn is None:
                raise ValueError(f"Unsupported transfer dataset: {ds_name!r}")
            try:
                train_ds, test_ds = loader_fn(root, transform)
            except Exception as exc:
                logger.warning("Skipping transfer dataset %s (not staged at %s): %s", ds_name, root, exc)
                continue
            tr_x, tr_y = extractor.extract_labeled(train_ds)
            te_x, te_y = extractor.extract_labeled(test_ds)
            metrics = evaluate_linear_transfer_from_features(tr_x, tr_y, te_x, te_y, seed=args.seed)
            top1_scores.append(metrics["top1"])
            mpc_scores.append(metrics["mean_per_class"])
            rows.append({"dataset": ds_name, **metrics})
            logger.info(
                "Transfer %-12s: Top-1=%.2f%% MPC=%.2f%% (C=%.4g)",
                ds_name,
                metrics["top1"],
                metrics["mean_per_class"],
                metrics["best_C"],
            )

        if top1_scores:
            rows.append(
                {
                    "dataset": "average",
                    "top1": float(np.mean(top1_scores)),
                    "mean_per_class": float(np.mean(mpc_scores)),
                    "best_C": 0.0,
                }
            )

        csv_path = out_dir / "results-transfer.csv"
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=["dataset", "top1", "mean_per_class", "best_C"])
            writer.writeheader()
            for row in rows:
                writer.writerow(row)
        with open(out_dir / "results.json", "w", encoding="utf-8") as f:
            json.dump(rows, f, indent=2)
        logger.info("Saved transfer results to %s", csv_path)


if __name__ == "__main__":
    main()
