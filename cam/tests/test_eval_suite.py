"""Behavioral tests for frozen dense, retrieval, video, and transfer evaluation suites."""

import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from cam.eval.davis import (
    compute_contour_fmeasure,
    compute_region_jaccard,
    propagate_label_frame,
)
from cam.eval.retrieval import (
    compute_average_precision,
    compute_copydays_map,
    compute_oxford_paris_map,
)
from cam.eval.segmentation import (
    LinearSegHead,
    build_ade20k_scheduler,
    compute_segmentation_metrics,
    sliding_window_inference,
    update_confusion_matrix,
)
from cam.eval.transfer import (
    DEFAULT_TRANSFER_DATASETS,
    SUPPORTED_TRANSFER_DATASETS,
    evaluate_linear_transfer_from_features,
    make_transfer_eval_transform,
)


def test_segmentation_metrics_and_sliding_window():
    """Confusion-matrix mIoU/aAcc/mAcc ignore index 255 and sliding-window inference covers full HxW."""
    # 3 classes: class 0 has 2 TP, 1 FP (from class 1); class 1 has 1 TP, 1 FN; class 2 has 1 TP; 2 ignored
    target = torch.tensor([[0, 0, 1, 1, 2, 255, 255]], dtype=torch.long)
    pred = torch.tensor([[0, 0, 0, 1, 2, 0, 1]], dtype=torch.long)

    conf = torch.zeros((3, 3), dtype=torch.int64)
    update_confusion_matrix(conf, pred, target, num_classes=3, ignore_index=255)
    metrics = compute_segmentation_metrics(conf)

    # Exact hand-computed values:
    # IoU_0 = 2/3, IoU_1 = 1/2, IoU_2 = 1/1 -> mIoU = (2/3 + 1/2 + 1)/3 * 100 = 72.222...
    # aAcc  = 4/5 * 100 = 80.0
    # mAcc  = (1.0 + 0.5 + 1.0)/3 * 100 = 83.333...
    assert abs(metrics["mIoU"] - (2.0 / 3.0 + 0.5 + 1.0) / 3.0 * 100.0) < 1e-4
    assert abs(metrics["aAcc"] - 80.0) < 1e-4
    assert abs(metrics["mAcc"] - (1.0 + 0.5 + 1.0) / 3.0 * 100.0) < 1e-4

    # Verify LinearSegHead + sliding-window inference preserves spatial dimensions
    head = LinearSegHead(in_channels=16, num_classes=5, use_batchnorm=True, dropout=0.0)
    head.eval()
    # Constant predictor taking [B, 3, h, w] -> [B, 5, h, w] via LinearSegHead
    def _dummy_forward(crop: torch.Tensor) -> torch.Tensor:
        b, _c, h, w = crop.shape
        feats = torch.ones((b, 16, h // 16, w // 16), dtype=crop.dtype)
        return head(feats, output_size=(h, w))

    img = torch.randn(1, 3, 96, 128)
    logits = sliding_window_inference(img, _dummy_forward, crop_size=64, stride=32, num_classes=5)
    assert logits.shape == (1, 5, 96, 128)
    assert torch.isfinite(logits).all()

    # Verify ADE20K WarmupOneCycleLR builds cleanly and preserves AdamW beta1=0.9
    opt = torch.optim.AdamW(head.parameters(), lr=1e-3, betas=(0.9, 0.999), weight_decay=1e-3)
    sched = build_ade20k_scheduler(opt, total_iters=20, warmup_iters=5, lr=1e-3)
    for _ in range(10):
        opt.step()
        sched.step()
    assert abs(opt.param_groups[0]["betas"][0] - 0.9) < 1e-6
    assert opt.param_groups[0]["lr"] > 0.0


def test_davis_label_propagation_and_jf_metrics():
    """DAVIS J/F metrics match analytical values and label propagation routes matching patches accurately."""
    gt = np.zeros((16, 16), dtype=bool)
    gt[4:12, 4:12] = True  # 8x8 = 64 px
    assert compute_region_jaccard(gt, gt) == 1.0
    assert compute_contour_fmeasure(gt, gt) == 1.0

    shifted = np.zeros((16, 16), dtype=bool)
    shifted[4:12, 8:16] = True  # 4x8 = 32 px overlap, 96 px union -> J = 1/3
    assert abs(compute_region_jaccard(shifted, gt) - (1.0 / 3.0)) < 1e-6

    # Label propagation: 2x2 patch grid, 2 classes (bg=0, fg=1), 4-dim orthogonal features
    fg_vec = torch.tensor([1.0, 0.0, 0.0, 0.0])
    bg_vec = torch.tensor([0.0, 1.0, 0.0, 0.0])
    mem_feats = torch.stack([fg_vec, bg_vec, bg_vec, bg_vec], dim=0).unsqueeze(0)  # [1, 4, 4]
    mem_labels = torch.tensor([[[0.0, 1.0], [1.0, 0.0], [1.0, 0.0], [1.0, 0.0]]])  # [1, 4, 2]
    # Query frame swaps fg to patch index 1
    curr_feat = torch.stack([bg_vec, fg_vec, bg_vec, bg_vec], dim=0)  # [4, 4]
    neigh = torch.ones((4, 4), dtype=torch.bool)

    pred_probs = propagate_label_frame(
        curr_feat=curr_feat,
        mem_feats=mem_feats,
        mem_labels=mem_labels,
        neighborhood_mask=neigh,
        topk=2,
        temperature=0.05,
    )
    assert pred_probs.shape == (4, 2)
    assert pred_probs.argmax(dim=-1).tolist() == [0, 1, 0, 0]


def test_retrieval_oxford_paris_and_copydays_map():
    """Radenovic ROx/RPar mAP excludes junk images and Copydays Strong computes exact mAP."""
    # Exact AP check: 2 positives at ranks 0 and 2 (after removing junk at rank 1 -> ranks 0 and 1!)
    ap_no_junk = compute_average_precision(ranks=np.array([0, 3, 1, 2]), positives={0, 1}, junk=set())
    ap_with_junk = compute_average_precision(ranks=np.array([0, 3, 1, 2]), positives={0, 1}, junk={3})
    assert abs(ap_with_junk - 1.0) < 1e-6
    assert ap_no_junk < ap_with_junk

    # ROx/RPar synthetic embeddings: 2 queries, 4 db items
    db = F.normalize(torch.eye(4), dim=-1).numpy()
    queries = db[:2].copy()
    gnd = [
        {"easy": [0], "hard": [2], "junk": [3]},
        {"easy": [1], "hard": [], "junk": []},
    ]
    res = compute_oxford_paris_map(queries, db, gnd)
    assert set(res.keys()) == {"mAP_E", "mAP_M", "mAP_H"}
    assert abs(res["mAP_E"] - 100.0) < 1e-4

    # Copydays Strong: each query matches its exact original image
    cd_map = compute_copydays_map(
        query_feats=db[:3],
        query_ids=["img0", "img1", "img2"],
        db_feats=db,
        db_ids=["img0", "img1", "img2", "distractor0"],
    )
    assert abs(cd_map - 100.0) < 1e-4


def test_transfer_feature_eval_and_dataset_registry():
    """Transfer evaluator achieves 100% on separable clusters and resolves the Table IV Food-101 vs SUN397 set."""
    assert len(DEFAULT_TRANSFER_DATASETS) == 8
    assert "food101" in DEFAULT_TRANSFER_DATASETS
    assert "sun397" in SUPPORTED_TRANSFER_DATASETS
    for ds in ("cub200", "aircraft", "caltech101", "pets", "dtd", "food101", "flowers102", "cars"):
        assert ds in DEFAULT_TRANSFER_DATASETS

    rng = np.random.default_rng(0)
    n_classes, dim, n_per_class = 4, 16, 12
    centers = np.eye(dim)[:n_classes] * 5.0
    train_x = np.concatenate([centers[c] + rng.normal(0, 0.1, (n_per_class, dim)) for c in range(n_classes)])
    train_y = np.repeat(np.arange(n_classes), n_per_class)
    test_x = np.concatenate([centers[c] + rng.normal(0, 0.1, (5, dim)) for c in range(n_classes)])
    test_y = np.repeat(np.arange(n_classes), 5)

    metrics = evaluate_linear_transfer_from_features(
        train_feats=train_x,
        train_labels=train_y,
        test_feats=test_x,
        test_labels=test_y,
        c_values=(0.1, 1.0, 10.0),
    )
    assert abs(metrics["top1"] - 100.0) < 1e-4
    assert abs(metrics["mean_per_class"] - 100.0) < 1e-4

    # Verify transfer eval transform converts grayscale (e.g. Caltech-101) PIL images to 3-channel RGB
    gray_img = Image.new("L", (128, 128), color=128)
    tensor = make_transfer_eval_transform()(gray_img)
    assert tensor.shape == (3, 224, 224)
    assert torch.isfinite(tensor).all()


def test_eval_sbatch_scripts_use_small_g_and_scratch_outputs():
    """All parameterized LUMI eval scripts target small-g, use torchrun, mount cam-env.sqsh, and write to /scratch."""
    common_env = (REPO_ROOT / "scripts/lumi/_common_env.sh").read_text(encoding="utf-8")
    assert "cam-env.sqsh" in common_env
    assert "SINGULARITYENV_MIOPEN_USER_DB_PATH=" in common_env

    expected_scripts = (
        "scripts/lumi/eval_in1k.sbatch",
        "scripts/lumi/eval_lt_splits.sbatch",
        "scripts/lumi/eval_depth_nyu.sbatch",
        "scripts/lumi/eval_ade20k.sbatch",
        "scripts/lumi/eval_davis.sbatch",
        "scripts/lumi/eval_retrieval_copydays.sbatch",
        "scripts/lumi/eval_transfer.sbatch",
    )
    for rel_path in expected_scripts:
        path = REPO_ROOT / rel_path
        assert path.exists(), f"Missing LUMI eval script: {rel_path}"
        content = path.read_text(encoding="utf-8")
        assert "#SBATCH --partition=small-g" in content, f"{rel_path} must target small-g"
        assert "torch.distributed.run" in content, f"{rel_path} must launch via torch.distributed.run for job_context"
        assert "/scratch/project_465003462/thalles/CAM/eval/" in content, f"{rel_path} must output to /scratch"
        uses_common = "_common_env.sh" in content
        if not uses_common:
            assert "cam-env.sqsh" in content, f"{rel_path} must mount cam-env.sqsh"
            assert "SINGULARITYENV_MIOPEN_USER_DB_PATH=" in content, f"{rel_path} must isolate MIOpen cache to /tmp"


def test_depth_eval_entrypoint_imports_cleanly():
    """cam.eval.depth.run must import without optional cam.hub dependencies."""
    import importlib

    mod = importlib.import_module("cam.eval.depth.run")
    assert hasattr(mod, "benchmark_launcher")


def test_eval_entrypoints_calling_model_loader_enable_distributed():
    """Every cam/eval/*.py module invoking load_model_and_context must initialize distributed via job_context or enable()."""
    eval_dir = REPO_ROOT / "cam" / "eval"
    checked = 0
    for py_path in sorted(eval_dir.glob("*.py")):
        if py_path.name == "setup.py":
            continue
        source = py_path.read_text(encoding="utf-8")
        if "load_model_and_context(" not in source:
            continue
        checked += 1
        assert ("job_context(" in source) or ("distributed.enable(" in source), (
            f"{py_path.relative_to(REPO_ROOT)} calls load_model_and_context() without job_context() or distributed.enable()"
        )
    assert checked >= 5, f"Expected >= 5 eval entrypoints using load_model_and_context, found {checked}"
