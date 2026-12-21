"""Frozen-backbone linear semantic segmentation evaluator (ADE20K protocol).

Follows the exact DINOv3 / prior CAM ADE20K linear probing protocol (`segmentation_config.yaml`):
- Frozen ViT backbone (`LAST` layer normalized patch tokens reshaped to spatial grid)
- `SyncBatchNorm` (or `BatchNorm2d` on 1 GPU) + `Dropout2d` + `Conv2d(C, num_classes, 1)` linear head
- Random resize ratio `[0.5, 2.0]`, random 512x512 crop, horizontal flip, `reduce_zero_label=True`
- `WarmupOneCycleLR` (40,000 iters, 1,500 warmup), AdamW (`lr=1e-3`, `wd=1e-3`)
- Sliding-window evaluation (`crop_size=512, stride=341`) reporting `mIoU`, `mAcc`, `aAcc`
"""

import argparse
import csv
import json
import logging
import os
import random
from pathlib import Path
from typing import Callable, Dict, Tuple

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, Dataset
from torch.utils.data.distributed import DistributedSampler
from torchvision.transforms import functional as TF

import cam.distributed as distributed
from cam.data.datasets.ade20k import ADE20K
from cam.eval.depth.schedulers import WarmupOneCycleLR
from cam.eval.setup import ModelConfig, load_model_and_context

logger = logging.getLogger("cam")

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
IGNORE_INDEX = 255


class LinearSegHead(nn.Module):
    """Frozen-feature linear semantic segmentation head (BatchNorm + Dropout + 1x1 Conv)."""

    def __init__(
        self,
        in_channels: int,
        num_classes: int = 150,
        use_batchnorm: bool = True,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.bn = nn.BatchNorm2d(in_channels) if use_batchnorm else nn.Identity()
        self.dropout = nn.Dropout2d(dropout) if dropout > 0 else nn.Identity()
        self.conv = nn.Conv2d(in_channels, num_classes, kernel_size=1)

    def forward(self, features: torch.Tensor, output_size: Tuple[int, int]) -> torch.Tensor:
        x = self.bn(features)
        x = self.dropout(x)
        logits = self.conv(x)
        return F.interpolate(logits, size=output_size, mode="bilinear", align_corners=False)


class FrozenBackboneSegModel(nn.Module):
    """Wraps a frozen ViT backbone and trainable LinearSegHead."""

    def __init__(
        self,
        backbone: nn.Module,
        in_channels: int,
        num_classes: int = 150,
        use_batchnorm: bool = True,
        dropout: float = 0.1,
        autocast_dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__()
        self.backbone = backbone
        self.backbone.eval()
        for p in self.backbone.parameters():
            p.requires_grad_(False)
        self.head = LinearSegHead(
            in_channels=in_channels,
            num_classes=num_classes,
            use_batchnorm=use_batchnorm,
            dropout=dropout,
        )
        self.autocast_dtype = autocast_dtype

    def extract_features(self, images: torch.Tensor) -> Tuple[torch.Tensor, Tuple[int, int], Tuple[int, int]]:
        h, w = images.shape[-2:]
        patch_size = int(getattr(self.backbone, "patch_size", 16))
        pad_h = (patch_size - h % patch_size) % patch_size
        pad_w = (patch_size - w % patch_size) % patch_size
        if pad_h > 0 or pad_w > 0:
            images = F.pad(images, (0, pad_w, 0, pad_h), mode="reflect")
        with torch.no_grad(), torch.amp.autocast(
            device_type=images.device.type,
            dtype=self.autocast_dtype,
            enabled=images.device.type == "cuda" and self.autocast_dtype != torch.float32,
        ):
            feat = self.backbone.get_intermediate_layers(images, n=1, reshape=True, norm=True)[0]
        return feat.float(), (int(images.shape[-2]), int(images.shape[-1])), (h, w)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        feat, padded_hw, orig_hw = self.extract_features(images)
        logits = self.head(feat, output_size=padded_hw)
        if padded_hw != orig_hw:
            logits = logits[:, :, : orig_hw[0], : orig_hw[1]]
        return logits


def build_ade20k_scheduler(
    optimizer: torch.optim.Optimizer,
    total_iters: int,
    warmup_iters: int,
    lr: float,
) -> WarmupOneCycleLR:
    """Builds WarmupOneCycleLR matching `segmentation_config.yaml` (preserving AdamW beta1=0.9)."""
    return WarmupOneCycleLR(
        optimizer=optimizer,
        total_steps=total_iters,
        warmup_iters=warmup_iters,
        warmup_ratio=1e-6,
        max_lr=lr,
        final_div_factor=float("inf"),
        pct_start=0.0,
        anneal_strategy="cos",
        use_beta1=False,
        update_momentum=False,
    )


def update_confusion_matrix(
    conf_mat: torch.Tensor,
    pred: torch.Tensor,
    target: torch.Tensor,
    num_classes: int,
    ignore_index: int = IGNORE_INDEX,
) -> None:
    """Accumulates pixel-level confusion matrix in-place."""
    pred_flat = pred.reshape(-1)
    target_flat = target.reshape(-1)
    valid = (target_flat != ignore_index) & (target_flat >= 0) & (target_flat < num_classes)
    if not valid.any():
        return
    inds = target_flat[valid] * num_classes + pred_flat[valid]
    bins = torch.bincount(inds, minlength=num_classes * num_classes).reshape(num_classes, num_classes)
    conf_mat += bins.to(conf_mat.device)


def compute_segmentation_metrics(conf_mat: torch.Tensor) -> Dict[str, float]:
    """Computes ADE20K mIoU, mAcc, and aAcc (%) from a [C, C] confusion matrix."""
    mat = conf_mat.double()
    tp = torch.diag(mat)
    gt_total = mat.sum(dim=1)
    pred_total = mat.sum(dim=0)
    union = gt_total + pred_total - tp

    valid_iou = union > 0
    iou = torch.where(valid_iou, tp / union.clamp_min(1.0), torch.zeros_like(tp))
    miou = float(iou[valid_iou].mean().item() * 100.0) if valid_iou.any() else 0.0

    valid_acc = gt_total > 0
    class_acc = torch.where(valid_acc, tp / gt_total.clamp_min(1.0), torch.zeros_like(tp))
    macc = float(class_acc[valid_acc].mean().item() * 100.0) if valid_acc.any() else 0.0

    total_pixels = float(mat.sum().item())
    aacc = float(tp.sum().item() / max(total_pixels, 1.0) * 100.0)
    return {"mIoU": miou, "mAcc": macc, "aAcc": aacc}


@torch.no_grad()
def sliding_window_inference(
    images: torch.Tensor,
    forward_fn: Callable[[torch.Tensor], torch.Tensor],
    crop_size: int = 512,
    stride: int = 341,
    num_classes: int = 150,
) -> torch.Tensor:
    """Runs overlapping sliding-window semantic segmentation inference over arbitrary HxW."""
    b, _c, h, w = images.shape
    if h <= crop_size and w <= crop_size:
        return forward_fn(images)

    h_grids = max(h - crop_size + stride - 1, 0) // stride + 1
    w_grids = max(w - crop_size + stride - 1, 0) // stride + 1
    preds = images.new_zeros((b, num_classes, h, w), dtype=torch.float32)
    counts = images.new_zeros((b, 1, h, w), dtype=torch.float32)

    for h_idx in range(h_grids):
        for w_idx in range(w_grids):
            y1 = h_idx * stride
            x1 = w_idx * stride
            y2 = min(y1 + crop_size, h)
            x2 = min(x1 + crop_size, w)
            y1 = max(y2 - crop_size, 0)
            x1 = max(x2 - crop_size, 0)
            crop = images[:, :, y1:y2, x1:x2]
            crop_logits = forward_fn(crop)
            preds[:, :, y1:y2, x1:x2] += crop_logits
            counts[:, :, y1:y2, x1:x2] += 1.0

    return preds / counts.clamp_min(1.0)


class ADE20KSegDataset(Dataset):
    """ADE20K dataset wrapper with standard DINOv3 linear segmentation augmentations."""

    def __init__(
        self,
        root: str,
        split: ADE20K.Split,
        crop_size: int = 512,
        is_train: bool = True,
        reduce_zero_label: bool = True,
    ) -> None:
        self.base = ADE20K(split=split, root=root)
        self.crop_size = crop_size
        self.is_train = is_train
        self.reduce_zero_label = reduce_zero_label

    def __len__(self) -> int:
        return len(self.base)

    def _convert_label(self, mask_img: Image.Image) -> torch.Tensor:
        arr = np.array(mask_img, dtype=np.int64)
        if self.reduce_zero_label:
            # ADE20K background class 0 -> IGNORE_INDEX (255), classes 1..150 -> 0..149
            arr = np.where(arr == 0, IGNORE_INDEX, arr - 1)
        return torch.from_numpy(arr)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        img, mask = self.base[idx]
        if self.is_train:
            scale = random.uniform(0.5, 2.0)
            w, h = img.size
            short_side = min(h, w)
            target_short = max(int(round(self.crop_size * scale)), 1)
            new_h = max(int(round(h * target_short / max(short_side, 1))), 1)
            new_w = max(int(round(w * target_short / max(short_side, 1))), 1)
            img = TF.resize(img, [new_h, new_w], interpolation=TF.InterpolationMode.BILINEAR)
            mask = TF.resize(mask, [new_h, new_w], interpolation=TF.InterpolationMode.NEAREST)

            pad_h = max(self.crop_size - new_h, 0)
            pad_w = max(self.crop_size - new_w, 0)
            if pad_h > 0 or pad_w > 0:
                img = TF.pad(img, [0, 0, pad_w, pad_h], fill=0)
                mask = TF.pad(mask, [0, 0, pad_w, pad_h], fill=0)

            cur_w, cur_h = img.size
            top = random.randint(0, cur_h - self.crop_size)
            left = random.randint(0, cur_w - self.crop_size)
            img = TF.crop(img, top, left, self.crop_size, self.crop_size)
            mask = TF.crop(mask, top, left, self.crop_size, self.crop_size)

            if random.random() < 0.5:
                img = TF.hflip(img)
                mask = TF.hflip(mask)
        else:
            w, h = img.size
            short_side = min(h, w)
            scale = self.crop_size / max(short_side, 1)
            new_h = max(int(round(h * scale)), 1)
            new_w = max(int(round(w * scale)), 1)
            img = TF.resize(img, [new_h, new_w], interpolation=TF.InterpolationMode.BILINEAR)

        img_tensor = TF.normalize(TF.to_tensor(img), mean=IMAGENET_MEAN, std=IMAGENET_STD)
        mask_tensor = self._convert_label(mask)
        return img_tensor, mask_tensor


@torch.no_grad()
def evaluate_segmentation(
    model: nn.Module,
    val_loader: DataLoader,
    num_classes: int,
    crop_size: int,
    stride: int,
    device: torch.device,
) -> Dict[str, float]:
    """Evaluates segmentation model over validation set with sliding-window inference."""
    model.eval()
    conf_mat = torch.zeros((num_classes, num_classes), dtype=torch.int64, device=device)

    for images, targets in val_loader:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        logits = sliding_window_inference(
            images,
            forward_fn=model,
            crop_size=crop_size,
            stride=stride,
            num_classes=num_classes,
        )
        if logits.shape[-2:] != targets.shape[-2:]:
            logits = F.interpolate(logits, size=targets.shape[-2:], mode="bilinear", align_corners=False)
        preds = logits.argmax(dim=1)
        update_confusion_matrix(conf_mat, preds, targets, num_classes=num_classes, ignore_index=IGNORE_INDEX)

    if dist.is_initialized():
        dist.all_reduce(conf_mat, op=dist.ReduceOp.SUM)
    return compute_segmentation_metrics(conf_mat)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser("ADE20K Frozen Linear Semantic Segmentation Evaluation")
    parser.add_argument("--config-file", required=True, help="Pre-training model config YAML")
    parser.add_argument("--pretrained-weights", required=True, help="Checkpoint path (.pth or DCP dir)")
    parser.add_argument("--data-root", required=True, help="Path to ADEChallengeData2016 directory")
    parser.add_argument("--output-dir", required=True, help="Directory to write metrics and checkpoints")
    parser.add_argument("--num-classes", type=int, default=150)
    parser.add_argument("--batch-size", type=int, default=2, help="Per-GPU batch size (2 x 8 GPUs = 16)")
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--total-iters", type=int, default=40000)
    parser.add_argument("--warmup-iters", type=int, default=1500)
    parser.add_argument("--eval-interval", type=int, default=5000)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-3)
    parser.add_argument("--crop-size", type=int, default=512)
    parser.add_argument("--stride", type=int, default=341)
    parser.add_argument("--seed", type=int, default=100)
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    distributed.enable(overwrite=True)
    rank = distributed.get_rank()
    world_size = distributed.get_world_size()
    local_rank = int(os.environ.get("LOCAL_RANK", str(rank)))
    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")

    torch.manual_seed(args.seed + rank)
    np.random.seed(args.seed + rank)
    random.seed(args.seed + rank)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    backbone, ctx = load_model_and_context(
        ModelConfig(config_file=args.config_file, pretrained_weights=args.pretrained_weights),
        output_dir=str(out_dir),
    )
    in_channels = int(getattr(backbone, "embed_dim", 768))
    seg_model = FrozenBackboneSegModel(
        backbone=backbone,
        in_channels=in_channels,
        num_classes=args.num_classes,
        use_batchnorm=True,
        dropout=0.1,
        autocast_dtype=ctx["autocast_dtype"],
    ).to(device)

    ddp_head: nn.Module
    if world_size > 1:
        seg_model.head = nn.SyncBatchNorm.convert_sync_batchnorm(seg_model.head)  # type: ignore[assignment]
        ddp_head = DistributedDataParallel(seg_model.head, device_ids=[local_rank])
    else:
        ddp_head = seg_model.head

    train_ds = ADE20KSegDataset(args.data_root, split=ADE20K.Split.TRAIN, crop_size=args.crop_size, is_train=True)
    val_ds = ADE20KSegDataset(args.data_root, split=ADE20K.Split.VAL, crop_size=args.crop_size, is_train=False)

    train_sampler = DistributedSampler(train_ds, num_replicas=world_size, rank=rank, shuffle=True)
    val_sampler = DistributedSampler(val_ds, num_replicas=world_size, rank=rank, shuffle=False)

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        sampler=train_sampler,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=1,
        sampler=val_sampler,
        num_workers=args.num_workers,
        pin_memory=True,
    )

    optimizer = torch.optim.AdamW(
        ddp_head.parameters(),
        lr=args.lr,
        betas=(0.9, 0.999),
        weight_decay=args.weight_decay,
    )
    scheduler = build_ade20k_scheduler(
        optimizer=optimizer,
        total_iters=args.total_iters,
        warmup_iters=args.warmup_iters,
        lr=args.lr,
    )
    criterion = nn.CrossEntropyLoss(ignore_index=IGNORE_INDEX)

    best_metrics: Dict[str, float] = {"mIoU": -1.0, "mAcc": 0.0, "aAcc": 0.0}
    step = 0
    epoch = 0
    while step < args.total_iters:
        train_sampler.set_epoch(epoch)
        epoch += 1
        ddp_head.train()
        for images, targets in train_loader:
            if step >= args.total_iters:
                break
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)

            feat, padded_hw, orig_hw = seg_model.extract_features(images)
            logits = ddp_head(feat, output_size=padded_hw)
            if padded_hw != orig_hw:
                logits = logits[:, :, : orig_hw[0], : orig_hw[1]]
            loss = criterion(logits, targets)

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            scheduler.step()
            step += 1

            if rank == 0 and step % 200 == 0:
                logger.info("ADE20K Train [%d/%d] loss=%.4f lr=%.6f", step, args.total_iters, loss.item(), optimizer.param_groups[0]["lr"])

            if step % args.eval_interval == 0 or step == args.total_iters:
                metrics = evaluate_segmentation(
                    model=seg_model,
                    val_loader=val_loader,
                    num_classes=args.num_classes,
                    crop_size=args.crop_size,
                    stride=args.stride,
                    device=device,
                )
                ddp_head.train()
                if metrics["mIoU"] > best_metrics["mIoU"]:
                    best_metrics = dict(metrics)
                if rank == 0:
                    logger.info("ADE20K Step %d: %s (best mIoU=%.2f)", step, metrics, best_metrics["mIoU"])

    if rank == 0:
        csv_path = out_dir / "results-semantic-segmentation.csv"
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=["mIoU", "mAcc", "aAcc"])
            writer.writeheader()
            writer.writerow({k: f"{best_metrics[k]:.4f}" for k in ("mIoU", "mAcc", "aAcc")})
        with open(out_dir / "results.json", "w", encoding="utf-8") as f:
            json.dump(best_metrics, f, indent=2)
        logger.info("Saved ADE20K results to %s: %s", csv_path, best_metrics)

    if dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
