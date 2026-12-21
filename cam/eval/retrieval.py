"""Frozen-feature Image Retrieval (ROxford5k / RParis6k) and Copy Detection (INRIA Copydays Strong)."""

import argparse
import csv
import json
import logging
import pickle
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from cam.data.transforms import make_classification_eval_transform
from cam.eval.setup import ModelConfig, load_model_and_context

logger = logging.getLogger("cam")


def compute_average_precision(
    ranks: np.ndarray,
    positives: Set[int],
    junk: Optional[Set[int]] = None,
) -> float:
    """Computes exact Radenovic et al. (2018) trapezoidal Average Precision for one query."""
    if not positives:
        return 0.0
    junk_set = junk or set()
    filtered = [int(idx) for idx in ranks if int(idx) not in junk_set]
    hits = [i for i, idx in enumerate(filtered) if idx in positives]
    if not hits:
        return 0.0

    ap = 0.0
    recall_step = 1.0 / float(len(positives))
    for j, rank_pos in enumerate(hits):
        precision = 1.0 if rank_pos == 0 else float(j) / float(rank_pos)
        new_precision = float(j + 1) / float(rank_pos + 1)
        ap += (precision + new_precision) * recall_step / 2.0
    return float(ap)


def compute_oxford_paris_map(
    query_feats: np.ndarray,
    db_feats: np.ndarray,
    gnd: Sequence[Dict[str, Any]],
) -> Dict[str, float]:
    """Computes Easy, Medium, and Hard mAP (%) on ROxford5k or RParis6k."""
    q = query_feats.astype(np.float32)
    d = db_feats.astype(np.float32)
    q = q / np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-8)
    d = d / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-8)

    sims = q @ d.T  # [Q, N_db]
    order = np.argsort(-sims, axis=1)

    aps_e: List[float] = []
    aps_m: List[float] = []
    aps_h: List[float] = []
    for i, entry in enumerate(gnd):
        easy = set(int(x) for x in entry.get("easy", []))
        hard = set(int(x) for x in entry.get("hard", []))
        junk = set(int(x) for x in entry.get("junk", []))
        ranks = order[i]

        if easy:
            aps_e.append(compute_average_precision(ranks, easy, junk | hard))
        med = easy | hard
        if med:
            aps_m.append(compute_average_precision(ranks, med, junk))
        if hard:
            aps_h.append(compute_average_precision(ranks, hard, junk | easy))

    return {
        "mAP_E": float(np.mean(aps_e) * 100.0) if aps_e else 0.0,
        "mAP_M": float(np.mean(aps_m) * 100.0) if aps_m else 0.0,
        "mAP_H": float(np.mean(aps_h) * 100.0) if aps_h else 0.0,
    }


def compute_copydays_map(
    query_feats: np.ndarray,
    query_ids: Sequence[str],
    db_feats: np.ndarray,
    db_ids: Sequence[str],
) -> float:
    """Computes INRIA Copydays Strong mAP (%) where matching stem IDs are positives."""
    q = query_feats.astype(np.float32)
    d = db_feats.astype(np.float32)
    q = q / np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-8)
    d = d / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-8)

    sims = q @ d.T
    order = np.argsort(-sims, axis=1)
    id_to_db_indices: Dict[str, Set[int]] = {}
    for idx, did in enumerate(db_ids):
        id_to_db_indices.setdefault(did, set()).add(idx)

    aps = []
    for i, qid in enumerate(query_ids):
        positives = id_to_db_indices.get(qid, set())
        if positives:
            aps.append(compute_average_precision(order[i], positives))
    return float(np.mean(aps) * 100.0) if aps else 0.0


class _ImagePathDataset(Dataset):
    def __init__(self, paths: Sequence[Path], bboxes: Optional[Sequence[Optional[Sequence[float]]]] = None) -> None:
        self.paths = list(paths)
        self.bboxes = list(bboxes) if bboxes is not None else [None] * len(self.paths)
        self.transform = make_classification_eval_transform(resize_size=256, crop_size=224)

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int) -> torch.Tensor:
        img = Image.open(self.paths[idx]).convert("RGB")
        bbx = self.bboxes[idx]
        if bbx is not None and len(bbx) == 4:
            img = img.crop((bbx[0], bbx[1], bbx[2], bbx[3]))
        return self.transform(img)


@torch.no_grad()
def extract_cls_embeddings(
    backbone: torch.nn.Module,
    paths: Sequence[Path],
    autocast_dtype: torch.dtype,
    device: torch.device,
    bboxes: Optional[Sequence[Optional[Sequence[float]]]] = None,
    batch_size: int = 128,
    num_workers: int = 4,
) -> np.ndarray:
    """Extracts L2-normalized frozen CLS features for a sequence of image paths."""
    ds = _ImagePathDataset(paths, bboxes=bboxes)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)
    feats = []
    for batch in loader:
        x = batch.to(device, non_blocking=True)
        with torch.amp.autocast(
            device_type=device.type,
            dtype=autocast_dtype,
            enabled=device.type == "cuda" and autocast_dtype != torch.float32,
        ):
            out = backbone(x)
        feats.append(F.normalize(out.float(), dim=-1).cpu().numpy())
    return np.concatenate(feats, axis=0)


def eval_oxford_paris(
    backbone: torch.nn.Module,
    dataset_name: str,
    retrieval_root: Path,
    autocast_dtype: torch.dtype,
    device: torch.device,
    batch_size: int,
    num_workers: int,
) -> Dict[str, float]:
    ds_dir = retrieval_root / dataset_name
    gnd_path = ds_dir / f"gnd_{dataset_name}.pkl"
    with open(gnd_path, "rb") as f:
        cfg = pickle.load(f)

    jpg_dir = ds_dir / "jpg"
    db_paths = [jpg_dir / f"{name}.jpg" for name in cfg["imlist"]]
    q_paths = [jpg_dir / f"{name}.jpg" for name in cfg["qimlist"]]
    q_bboxes = [entry.get("bbx") for entry in cfg["gnd"]]

    db_feats = extract_cls_embeddings(backbone, db_paths, autocast_dtype, device, batch_size=batch_size, num_workers=num_workers)
    q_feats = extract_cls_embeddings(backbone, q_paths, autocast_dtype, device, bboxes=q_bboxes, batch_size=batch_size, num_workers=num_workers)
    return compute_oxford_paris_map(q_feats, db_feats, cfg["gnd"])


def eval_copydays_strong(
    backbone: torch.nn.Module,
    copydays_root: Path,
    autocast_dtype: torch.dtype,
    device: torch.device,
    batch_size: int,
    num_workers: int,
) -> float:
    orig_dir = copydays_root / "original"
    strong_dir = copydays_root / "strong"
    dist_dir = copydays_root / "distractors"

    orig_paths = sorted(p for p in orig_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    strong_paths = sorted(p for p in strong_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    dist_paths = (
        sorted(p for p in dist_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
        if dist_dir.exists()
        else []
    )

    def _stem_id(p: Path) -> str:
        # Copydays filenames share the leading 4-digit scene prefix (e.g., 200000.jpg -> 2000)
        return p.stem[:4]

    db_paths = orig_paths + dist_paths
    db_ids = [_stem_id(p) for p in orig_paths] + [f"dist_{i}" for i in range(len(dist_paths))]
    q_ids = [_stem_id(p) for p in strong_paths]

    db_feats = extract_cls_embeddings(backbone, db_paths, autocast_dtype, device, batch_size=batch_size, num_workers=num_workers)
    q_feats = extract_cls_embeddings(backbone, strong_paths, autocast_dtype, device, batch_size=batch_size, num_workers=num_workers)
    return compute_copydays_map(q_feats, q_ids, db_feats, db_ids)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser("Frozen Retrieval (ROx/RPar) & INRIA Copydays Strong Evaluation")
    parser.add_argument("--config-file", required=True)
    parser.add_argument("--pretrained-weights", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--retrieval-root", default="", help="Parent directory containing roxford5k/ and rparis6k/")
    parser.add_argument("--copydays-root", default="", help="Root directory containing original/, strong/, [distractors/]")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=4)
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

    summary: Dict[str, float] = {}
    if args.retrieval_root:
        rroot = Path(args.retrieval_root)
        for ds_name, prefix in (("roxford5k", "ROx"), ("rparis6k", "RPar")):
            if (rroot / ds_name / f"gnd_{ds_name}.pkl").exists():
                res = eval_oxford_paris(backbone, ds_name, rroot, ctx["autocast_dtype"], device, args.batch_size, args.num_workers)
                for k, v in res.items():
                    summary[f"{prefix}_{k}"] = v
                logger.info("%s: %s", prefix, res)
            else:
                logger.warning("Skipping %s: %s not found", ds_name, rroot / ds_name)

    if args.copydays_root:
        croot = Path(args.copydays_root)
        if (croot / "original").exists() and (croot / "strong").exists():
            cd_map = eval_copydays_strong(backbone, croot, ctx["autocast_dtype"], device, args.batch_size, args.num_workers)
            summary["Copydays_Strong_mAP"] = cd_map
            logger.info("Copydays Strong mAP: %.2f", cd_map)
        else:
            logger.warning("Skipping Copydays: %s missing original/ or strong/", croot)

    csv_path = out_dir / "results-retrieval.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary.keys()) or ["status"])
        writer.writeheader()
        writer.writerow({k: f"{v:.4f}" for k, v in summary.items()} if summary else {"status": "no_datasets_found"})
    with open(out_dir / "results.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    logger.info("Saved retrieval results to %s", csv_path)


if __name__ == "__main__":
    main()
