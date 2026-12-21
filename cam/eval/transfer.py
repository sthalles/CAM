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
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedShuffleSplit
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets as tv_datasets

from cam.data.transforms import make_classification_eval_transform
from cam.eval.setup import ModelConfig, load_model_and_context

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
SUPPORTED_TRANSFER_DATASETS: Tuple[str, ...] = DEFAULT_TRANSFER_DATASETS + ("sun397",)
DEFAULT_C_GRID: Tuple[float, ...] = tuple(float(c) for c in np.logspace(-4, 4, 17))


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
    x_tr = train_feats.astype(np.float64)
    y_tr = train_labels.astype(np.int64)
    x_te = test_feats.astype(np.float64)
    y_te = test_labels.astype(np.int64)

    x_tr = x_tr / np.maximum(np.linalg.norm(x_tr, axis=1, keepdims=True), 1e-8)
    x_te = x_te / np.maximum(np.linalg.norm(x_te, axis=1, keepdims=True), 1e-8)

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


def _load_transfer_splits(name: str, data_root: Path, transform) -> Tuple[Dataset, Dataset]:
    if name == "cub200":
        cub_dir = data_root / "CUB_200_2011"
        return _CUB200Dataset(cub_dir, True, transform), _CUB200Dataset(cub_dir, False, transform)
    if name == "aircraft":
        return (
            tv_datasets.FGVCAircraft(str(data_root), split="trainval", transform=transform, download=False),
            tv_datasets.FGVCAircraft(str(data_root), split="test", transform=transform, download=False),
        )
    if name == "pets":
        return (
            tv_datasets.OxfordIIITPet(str(data_root), split="trainval", transform=transform, download=False),
            tv_datasets.OxfordIIITPet(str(data_root), split="test", transform=transform, download=False),
        )
    if name == "dtd":
        tr = tv_datasets.DTD(str(data_root), split="train", transform=transform, download=False)
        val = tv_datasets.DTD(str(data_root), split="val", transform=transform, download=False)
        te = tv_datasets.DTD(str(data_root), split="test", transform=transform, download=False)
        return torch.utils.data.ConcatDataset([tr, val]), te
    if name == "food101":
        return (
            tv_datasets.Food101(str(data_root), split="train", transform=transform, download=False),
            tv_datasets.Food101(str(data_root), split="test", transform=transform, download=False),
        )
    if name == "flowers102":
        tr = tv_datasets.Flowers102(str(data_root), split="train", transform=transform, download=False)
        val = tv_datasets.Flowers102(str(data_root), split="val", transform=transform, download=False)
        te = tv_datasets.Flowers102(str(data_root), split="test", transform=transform, download=False)
        return torch.utils.data.ConcatDataset([tr, val]), te
    if name == "cars":
        return (
            tv_datasets.StanfordCars(str(data_root), split="train", transform=transform, download=False),
            tv_datasets.StanfordCars(str(data_root), split="test", transform=transform, download=False),
        )
    if name == "caltech101":
        # Deterministic 30-per-class train / remainder test split if standard folder is used
        tr_dir = data_root / "caltech101" / "train"
        te_dir = data_root / "caltech101" / "test"
        if tr_dir.exists() and te_dir.exists():
            return tv_datasets.ImageFolder(str(tr_dir), transform=transform), tv_datasets.ImageFolder(str(te_dir), transform=transform)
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
    if name == "sun397":
        tr_dir = data_root / "SUN397" / "train"
        te_dir = data_root / "SUN397" / "test"
        return tv_datasets.ImageFolder(str(tr_dir), transform=transform), tv_datasets.ImageFolder(str(te_dir), transform=transform)
    raise ValueError(f"Unsupported transfer dataset: {name!r}")


@torch.no_grad()
def _extract_features(
    backbone: torch.nn.Module,
    dataset: Dataset,
    autocast_dtype: torch.dtype,
    device: torch.device,
    batch_size: int,
    num_workers: int,
) -> Tuple[np.ndarray, np.ndarray]:
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)
    all_f, all_y = [], []
    for imgs, labels in loader:
        x = imgs.to(device, non_blocking=True)
        with torch.amp.autocast(
            device_type=device.type,
            dtype=autocast_dtype,
            enabled=device.type == "cuda" and autocast_dtype != torch.float32,
        ):
            out = backbone(x)
        all_f.append(F.normalize(out.float(), dim=-1).cpu().numpy())
        all_y.append(np.asarray(labels, dtype=np.int64))
    return np.concatenate(all_f, axis=0), np.concatenate(all_y, axis=0)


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

    backbone, ctx = load_model_and_context(
        ModelConfig(config_file=args.config_file, pretrained_weights=args.pretrained_weights),
        output_dir=str(out_dir),
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    transform = make_classification_eval_transform(resize_size=256, crop_size=224)
    root = Path(args.data_root)

    rows: List[Dict[str, object]] = []
    top1_scores: List[float] = []
    mpc_scores: List[float] = []
    for ds_name in args.datasets:
        try:
            train_ds, test_ds = _load_transfer_splits(ds_name, root, transform)
        except Exception as exc:
            logger.warning("Skipping transfer dataset %s (not staged at %s): %s", ds_name, root, exc)
            continue
        tr_x, tr_y = _extract_features(backbone, train_ds, ctx["autocast_dtype"], device, args.batch_size, args.num_workers)
        te_x, te_y = _extract_features(backbone, test_ds, ctx["autocast_dtype"], device, args.batch_size, args.num_workers)
        metrics = evaluate_linear_transfer_from_features(tr_x, tr_y, te_x, te_y, seed=args.seed)
        top1_scores.append(metrics["top1"])
        mpc_scores.append(metrics["mean_per_class"])
        rows.append({"dataset": ds_name, **metrics})
        logger.info("Transfer %-12s: Top-1=%.2f%% MPC=%.2f%% (C=%.4g)", ds_name, metrics["top1"], metrics["mean_per_class"], metrics["best_C"])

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
