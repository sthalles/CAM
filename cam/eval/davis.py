"""Frozen-feature DAVIS 2017 semi-supervised video object segmentation evaluator.

Implements the standard DINO / DINOv2 / DINOv3 label-propagation protocol over frozen
dense ViT patch tokens:
- Maintain a context queue containing frame 0 (ground-truth mask) plus the last `n_last_frames` frames
- Restrict spatial matching to a local patch neighborhood (`size_mask_neighborhood`)
- Propagate soft object probabilities via top-`k` temperature-scaled cosine affinity
- Report exact DAVIS 2017 region Jaccard `J_m`, contour F-measure `F_m`, and combined `(J&F)_m`
"""

import argparse
import csv
import json
import logging
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision.transforms import functional as TF

from cam.eval.setup import ModelConfig, load_model_and_context
from cam.run.init import job_context

try:
    from scipy.ndimage import binary_dilation, binary_erosion
except ImportError:  # pragma: no cover - stdlib/numpy fallback
    binary_dilation = None
    binary_erosion = None

logger = logging.getLogger("cam")

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def build_neighborhood_mask(h: int, w: int, radius: int, device: torch.device) -> torch.Tensor:
    """Returns a boolean [H*W, H*W] mask True when L-inf spatial distance <= radius."""
    ys = torch.arange(h, device=device)
    xs = torch.arange(w, device=device)
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")
    coords = torch.stack([gy.reshape(-1), gx.reshape(-1)], dim=1)  # [N, 2]
    diff = (coords.unsqueeze(1) - coords.unsqueeze(0)).abs().amax(dim=-1)
    return diff <= radius


@torch.no_grad()
def propagate_label_frame(
    curr_feat: torch.Tensor,
    mem_feats: torch.Tensor,
    mem_labels: torch.Tensor,
    neighborhood_mask: torch.Tensor,
    topk: int = 5,
    temperature: float = 0.07,
) -> torch.Tensor:
    """Propagates per-patch soft object labels from memory frames to the current frame.

    Args:
        curr_feat: L2-normalized [N, D] current-frame patch features.
        mem_feats: L2-normalized [T, N, D] context-frame patch features.
        mem_labels: Soft one-hot [T, N, C] context-frame patch masks.
        neighborhood_mask: Boolean [N, N] allowed spatial correspondence mask.
        topk: Number of nearest memory patches per query patch.
        temperature: Softmax temperature applied to cosine similarities.

    Returns:
        Predicted soft label probabilities of shape [N, C].
    """
    t_len, n_patches, _d = mem_feats.shape
    num_classes = mem_labels.shape[-1]

    curr_norm = F.normalize(curr_feat.float(), dim=-1)
    mem_norm = F.normalize(mem_feats.float(), dim=-1).reshape(t_len * n_patches, -1)
    mem_lab = mem_labels.float().reshape(t_len * n_patches, num_classes)

    sim = torch.matmul(curr_norm, mem_norm.t())  # [N, T*N]
    full_mask = neighborhood_mask.repeat(1, t_len)
    sim = sim.masked_fill(~full_mask, -1e9)

    k = min(topk, sim.shape[1])
    top_vals, top_idx = torch.topk(sim, k=k, dim=1)
    weights = F.softmax(top_vals / max(temperature, 1e-6), dim=1)  # [N, k]

    gathered_labels = mem_lab[top_idx]  # [N, k, C]
    probs = torch.einsum("nk,nkc->nc", weights, gathered_labels)
    return probs


def compute_region_jaccard(pred_mask: np.ndarray, gt_mask: np.ndarray) -> float:
    """Computes DAVIS region similarity (IoU / J) for a single binary object mask."""
    pred = pred_mask.astype(bool)
    gt = gt_mask.astype(bool)
    if not gt.any() and not pred.any():
        return 1.0
    inter = np.logical_and(pred, gt).sum()
    union = np.logical_or(pred, gt).sum()
    return float(inter) / float(max(union, 1))


def _morph_boundary(mask: np.ndarray) -> np.ndarray:
    """Extracts 1-pixel binary mask boundary using scipy or a pure-NumPy 4-neighbor fallback."""
    m = mask.astype(bool)
    if not m.any():
        return np.zeros_like(m, dtype=bool)
    if binary_erosion is not None:
        eroded = binary_erosion(m, border_value=0)
        return np.logical_xor(m, eroded)
    padded = np.pad(m, 1, mode="constant", constant_values=False)
    eroded = padded[1:-1, 1:-1] & padded[:-2, 1:-1] & padded[2:, 1:-1] & padded[1:-1, :-2] & padded[1:-1, 2:]
    return np.logical_xor(m, eroded)


def _dilate_disk(mask: np.ndarray, radius: int) -> np.ndarray:
    if radius <= 0 or not mask.any():
        return mask.astype(bool)
    yy, xx = np.ogrid[-radius : radius + 1, -radius : radius + 1]
    struct = (xx * xx + yy * yy) <= (radius * radius)
    if binary_dilation is not None:
        return binary_dilation(mask.astype(bool), structure=struct)
    out = np.zeros_like(mask, dtype=bool)
    h, w = mask.shape
    padded = np.pad(mask.astype(bool), radius, mode="constant", constant_values=False)
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            if struct[dy + radius, dx + radius]:
                out |= padded[radius + dy : radius + dy + h, radius + dx : radius + dx + w]
    return out


def compute_contour_fmeasure(pred_mask: np.ndarray, gt_mask: np.ndarray, bound_th: float = 0.008) -> float:
    """Computes DAVIS contour accuracy (F-measure) between binary predicted and GT masks."""
    pred = pred_mask.astype(bool)
    gt = gt_mask.astype(bool)
    if not gt.any() and not pred.any():
        return 1.0
    if not gt.any() or not pred.any():
        return 0.0

    diag = float(np.hypot(gt.shape[0], gt.shape[1]))
    bound_pix = max(1, int(np.ceil(bound_th * diag)))

    pred_b = _morph_boundary(pred)
    gt_b = _morph_boundary(gt)
    pred_dil = _dilate_disk(pred_b, bound_pix)
    gt_dil = _dilate_disk(gt_b, bound_pix)

    n_pred = int(pred_b.sum())
    n_gt = int(gt_b.sum())
    if n_pred == 0 and n_gt == 0:
        return 1.0
    if n_pred == 0 or n_gt == 0:
        return 0.0

    precision = float(np.logical_and(pred_b, gt_dil).sum()) / float(n_pred)
    recall = float(np.logical_and(gt_b, pred_dil).sum()) / float(n_gt)
    if precision + recall == 0.0:
        return 0.0
    return 2.0 * precision * recall / (precision + recall)


def _load_frame_tensor(img_path: Path, patch_size: int) -> Tuple[torch.Tensor, Tuple[int, int]]:
    img = Image.open(img_path).convert("RGB")
    w, h = img.size
    new_h = max(patch_size, (h // patch_size) * patch_size)
    new_w = max(patch_size, (w // patch_size) * patch_size)
    if (new_h, new_w) != (h, w):
        img = TF.resize(img, [new_h, new_w], interpolation=TF.InterpolationMode.BILINEAR)
    tensor = TF.normalize(TF.to_tensor(img), mean=IMAGENET_MEAN, std=IMAGENET_STD)
    return tensor, (h, w)


@torch.no_grad()
def evaluate_davis_sequence(
    backbone: torch.nn.Module,
    frame_paths: List[Path],
    annot_paths: List[Path],
    autocast_dtype: torch.dtype,
    device: torch.device,
    n_last_frames: int = 7,
    size_mask_neighborhood: int = 12,
    topk: int = 5,
    temperature: float = 0.07,
) -> Tuple[List[float], List[float]]:
    """Evaluates one DAVIS 2017 sequence and returns per-object (J, F) lists."""
    patch_size = int(getattr(backbone, "patch_size", 16))
    first_gt = np.array(Image.open(annot_paths[0]), dtype=np.int64)
    obj_ids = sorted(int(o) for o in np.unique(first_gt) if o > 0)
    num_classes = (max(obj_ids) + 1) if obj_ids else 1

    # Extract dense patch features for all frames in sequence
    feats_list: List[torch.Tensor] = []
    orig_hw: Tuple[int, int] = (int(first_gt.shape[0]), int(first_gt.shape[1]))
    feat_hw: Tuple[int, int] = (1, 1)
    for fp in frame_paths:
        frame_t, orig_hw = _load_frame_tensor(fp, patch_size)
        x = frame_t.unsqueeze(0).to(device)
        with torch.amp.autocast(
            device_type=device.type,
            dtype=autocast_dtype,
            enabled=device.type == "cuda" and autocast_dtype != torch.float32,
        ):
            feat = backbone.get_intermediate_layers(x, n=1, reshape=True, norm=True)[0]  # [1, D, fh, fw]
        feat_hw = (feat.shape[-2], feat.shape[-1])
        feats_list.append(F.normalize(feat[0].float().flatten(1).t(), dim=-1))  # [N, D]

    fh, fw = feat_hw
    neigh_mask = build_neighborhood_mask(fh, fw, radius=size_mask_neighborhood, device=device)

    first_onehot = F.one_hot(torch.from_numpy(first_gt).long(), num_classes=num_classes).permute(2, 0, 1).float()
    first_patch_labels = F.interpolate(
        first_onehot.unsqueeze(0), size=(fh, fw), mode="bilinear", align_corners=False
    )[0].flatten(1).t().to(device)  # [N, C]

    pred_patch_labels: List[torch.Tensor] = [first_patch_labels]
    pred_full_masks: List[np.ndarray] = [first_gt]

    for t in range(1, len(frame_paths)):
        ctx_indices = [0] + list(range(max(1, t - n_last_frames), t))
        mem_feats = torch.stack([feats_list[i] for i in ctx_indices], dim=0)
        mem_labels = torch.stack([pred_patch_labels[i] for i in ctx_indices], dim=0)
        probs = propagate_label_frame(
            curr_feat=feats_list[t],
            mem_feats=mem_feats,
            mem_labels=mem_labels,
            neighborhood_mask=neigh_mask,
            topk=topk,
            temperature=temperature,
        )
        pred_patch_labels.append(probs)
        up = F.interpolate(
            probs.t().reshape(1, num_classes, fh, fw),
            size=orig_hw,
            mode="bilinear",
            align_corners=False,
        )[0]
        pred_full_masks.append(up.argmax(dim=0).cpu().numpy())

    # Evaluate frames 1 .. T-2 (standard DAVIS protocol excludes first & last boundary frames)
    j_scores: List[float] = []
    f_scores: List[float] = []
    eval_indices = range(1, max(2, len(frame_paths) - 1))
    for oid in obj_ids:
        obj_j, obj_f = [], []
        for t in eval_indices:
            gt_t = np.array(Image.open(annot_paths[t]), dtype=np.int64)
            obj_j.append(compute_region_jaccard(pred_full_masks[t] == oid, gt_t == oid))
            obj_f.append(compute_contour_fmeasure(pred_full_masks[t] == oid, gt_t == oid))
        j_scores.append(float(np.mean(obj_j)) * 100.0)
        f_scores.append(float(np.mean(obj_f)) * 100.0)
    return j_scores, f_scores


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser("DAVIS 2017 Frozen Video Object Segmentation Evaluation")
    parser.add_argument("--config-file", required=True)
    parser.add_argument("--pretrained-weights", required=True)
    parser.add_argument("--data-root", required=True, help="Root of DAVIS-2017-trainval-480p")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--n-last-frames", type=int, default=7)
    parser.add_argument("--size-mask-neighborhood", type=int, default=12)
    parser.add_argument("--topk", type=int, default=5)
    parser.add_argument("--temperature", type=float, default=0.07)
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

        root = Path(args.data_root)
        val_list = root / "ImageSets" / "2017" / "val.txt"
        sequences = [line.strip() for line in val_list.read_text(encoding="utf-8").splitlines() if line.strip()]

        all_j: List[float] = []
        all_f: List[float] = []
        for seq in sequences:
            img_dir = root / "JPEGImages" / "480p" / seq
            ann_dir = root / "Annotations" / "480p" / seq
            frames = sorted(img_dir.glob("*.jpg"))
            annots = sorted(ann_dir.glob("*.png"))
            j_list, f_list = evaluate_davis_sequence(
                backbone=backbone,
                frame_paths=frames,
                annot_paths=annots,
                autocast_dtype=ctx["autocast_dtype"],
                device=device,
                n_last_frames=args.n_last_frames,
                size_mask_neighborhood=args.size_mask_neighborhood,
                topk=args.topk,
                temperature=args.temperature,
            )
            all_j.extend(j_list)
            all_f.extend(f_list)
            logger.info("DAVIS seq=%s: J=%.2f F=%.2f", seq, float(np.mean(j_list)), float(np.mean(f_list)))

        j_mean = float(np.mean(all_j)) if all_j else 0.0
        f_mean = float(np.mean(all_f)) if all_f else 0.0
        jf_mean = 0.5 * (j_mean + f_mean)
        results: Dict[str, float] = {"JF_m": jf_mean, "J_m": j_mean, "F_m": f_mean}

        csv_path = out_dir / "results-davis2017.csv"
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=["JF_m", "J_m", "F_m"])
            writer.writeheader()
            writer.writerow({k: f"{v:.4f}" for k, v in results.items()})
        with open(out_dir / "results.json", "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)
        logger.info("DAVIS 2017 Summary: %s (saved to %s)", results, csv_path)


if __name__ == "__main__":
    main()
