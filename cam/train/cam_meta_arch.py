# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This software may be used and distributed in accordance with
# the terms of the DINOv3 License Agreement.

import gc
import logging
from functools import partial

import torch
from omegaconf import OmegaConf
from torch import Tensor, nn

import cam.distributed as distributed
from cam.checkpointer import init_fsdp_model_from_checkpoint
from cam.configs import get_default_config
from cam.data import DataAugmentationDINO
from cam.fsdp.ac_compile_parallelize import ac_compile_parallelize
from cam.layers.cam_head import CAMHead, ParametricDINOHead
from cam.loss import CAMLoss, GramLoss, KoLeoLoss, KoLeoLossDistributed, iBOTPatchLoss
from cam.models import build_model_from_cfg
from cam.train.cosine_lr_scheduler import linear_warmup_cosine_decay
from cam.train.param_groups import fuse_params_groups, get_params_groups_with_decay_fsdp
from cam.utils import count_parameters
from cam.layers import Memory

logger = logging.getLogger("cam")


class CAMMetaArch(nn.Module):
    """
    Modified version of CAMMetaArchCompilable including gram loss:
    - Gram loss is used only if gram.use_loss is set to true
    """

    def __init__(self, cfg):
        super().__init__()

        # assert cfg.multidistillation.enabled is False
        assert cfg.crops.local_crops_number > 0
        assert cfg.ibot.separate_head is True
        assert cfg.train.centering == "sinkhorn_knopp"

        # For some reason FULL_SHARD doesn't work
        assert cfg.compute_precision.sharding_strategy == "SHARD_GRAD_OP"

        self.cfg = cfg

        student_model_dict = dict()
        teacher_model_dict = dict()
        gram_model_dict = dict()

        student_backbone, teacher_backbone, embed_dim = build_model_from_cfg(cfg)
        torch.cuda.empty_cache()
        gc.collect()
        # gram_backbone, _ = build_model_from_cfg(cfg, only_teacher=True)
        logger.info(f"Number of parameters: {count_parameters(student_backbone)}")
        student_model_dict["backbone"] = student_backbone
        teacher_model_dict["backbone"] = teacher_backbone
        # gram_model_dict["backbone"] = gram_backbone
        logger.info(f"OPTIONS -- architecture : embed_dim: {embed_dim}")

        self.embed_dim = embed_dim  # D
        self.dino_out_dim = cfg.dino.head_n_prototypes

        self._build_memory_banks(cfg)

        logger.info("OPTIONS -- DINO")
        logger.info(f"OPTIONS -- DINO -- loss_weight: {cfg.dino.loss_weight}")
        logger.info(f"OPTIONS -- DINO -- global_ignore_diagonal: {cfg.dino.global_ignore_diagonal}")
        logger.info(f"OPTIONS -- DINO -- head_n_prototypes: {cfg.dino.head_n_prototypes}")
        logger.info(f"OPTIONS -- DINO -- head_bottleneck_dim: {cfg.dino.head_bottleneck_dim}")
        logger.info(f"OPTIONS -- DINO -- head_hidden_dim: {cfg.dino.head_hidden_dim}")
        logger.info(f"OPTIONS -- DINO -- head_norm_last_layer: {cfg.dino.head_norm_last_layer}")
        head_cls = self._get_head_class()
        cam_head_class = partial(
            head_cls,
            in_dim=embed_dim,
            out_dim=cfg.dino.head_n_prototypes,
            hidden_dim=cfg.dino.head_hidden_dim,
            bottleneck_dim=cfg.dino.head_bottleneck_dim,
            nlayers=cfg.dino.head_nlayers,
            learnable_logit_scale=cfg.dino.get("head_learnable_logit_scale", False),
            logit_scale_init=cfg.dino.get("head_logit_scale_init", 1.0),
            logit_scale_min=cfg.dino.get("head_logit_scale_min", 0.5),
            logit_scale_max=cfg.dino.get("head_logit_scale_max", 2.5),
        )
        student_model_dict["cam_head"] = cam_head_class()
        teacher_model_dict["cam_head"] = cam_head_class()
        self.dino_loss = CAMLoss(self.dino_out_dim)

        logger.info("OPTIONS -- KOLEO")
        logger.info(f"OPTIONS -- KOLEO -- loss_weight: {cfg.dino.koleo_loss_weight}")
        logger.info(f"OPTIONS -- KOLEO -- distributed: {cfg.dino.koleo_loss_distributed}")
        if cfg.dino.koleo_loss_distributed:
            logger.info(f"OPTIONS -- KOLEO -- topk: {cfg.dino.koleo_topk}")
            logger.info(
                f"OPTIONS -- KOLEO -- distributed_loss_group_size: {cfg.dino.koleo_distributed_loss_group_size}"
            )
            assert cfg.dino.koleo_distributed_replicas == 0, (
                "Option `dino.koleo_distributed_replicas` is no longer supported"
            )
            self.koleo_loss = KoLeoLossDistributed(
                topk=cfg.dino.koleo_topk,
                loss_group_size=cfg.dino.koleo_distributed_loss_group_size,
            )
        else:
            assert cfg.dino.koleo_topk == 1, "Non-distributed KoLeo loss only supports `dino.koleo_topk=1`"
            self.koleo_loss = KoLeoLoss()

        logger.info("OPTIONS -- IBOT")
        logger.info(f"OPTIONS -- IBOT -- loss_weight: {cfg.ibot.loss_weight}")
        logger.info(f"OPTIONS -- IBOT masking -- ibot_mask_ratio_tuple: {cfg.ibot.mask_ratio_min_max}")
        logger.info(f"OPTIONS -- IBOT masking -- ibot_mask_sample_probability: {cfg.ibot.mask_sample_probability}")

        assert 0 <= cfg.ibot.mask_ratio_min_max[0] < cfg.ibot.mask_ratio_min_max[1] <= 1, (
            "provide a valid cfg.ibot.mask_ratio_min_max"
        )
        assert 0 <= cfg.ibot.mask_sample_probability <= 1, "provide a positive mask probability for ibot"
        logger.info(f"OPTIONS -- IBOT -- head_n_prototypes: {cfg.ibot.head_n_prototypes}")
        logger.info(f"OPTIONS -- IBOT -- head_bottleneck_dim: {cfg.ibot.head_bottleneck_dim}")
        logger.info(f"OPTIONS -- IBOT -- head_hidden_dim: {cfg.ibot.head_hidden_dim}")
        logger.info(f"OPTIONS -- IBOT -- head_norm_last_layer: {cfg.ibot.head_norm_last_layer}")
        ibot_head_class = partial(
            head_cls,
            in_dim=embed_dim,
            out_dim=cfg.ibot.head_n_prototypes,
            hidden_dim=cfg.ibot.head_hidden_dim,
            bottleneck_dim=cfg.ibot.head_bottleneck_dim,
            nlayers=cfg.ibot.head_nlayers,
            learnable_logit_scale=cfg.ibot.get("head_learnable_logit_scale", False),
            logit_scale_init=cfg.ibot.get("head_logit_scale_init", 1.0),
            logit_scale_min=cfg.ibot.get("head_logit_scale_min", 0.5),
            logit_scale_max=cfg.ibot.get("head_logit_scale_max", 2.5),
        )
        student_model_dict["ibot_head"] = ibot_head_class()
        teacher_model_dict["ibot_head"] = ibot_head_class()
        self.ibot_patch_loss = iBOTPatchLoss(cfg.ibot.head_n_prototypes)

        # Build student and teacher models
        self.student = nn.ModuleDict(student_model_dict)
        self.teacher = nn.ModuleDict(teacher_model_dict)
        self.model_ema = self.teacher  # this may be overwritten for distillation
        logger.info(f"Student and Teacher are built: they are both {cfg.student.arch} network.")

        if cfg.distillation.enabled:
            self._setup_distillation()
        # No grad is needed for these two
        self.teacher.requires_grad_(False)
        self.model_ema.requires_grad_(False)
        self.ema_params_lists = None

        # getting config params fixed:
        self.n_local_crops = self.cfg.crops.local_crops_number
        self.is_distillation_enabled = self.cfg.distillation.enabled
        self.dino_global_ignore_diagonal = self.cfg.dino.global_ignore_diagonal
        self.dino_loss_weight = self.cfg.dino.loss_weight
        self.dino_koleo_loss_weight = self.cfg.dino.koleo_loss_weight
        self.ibot_loss_weight = self.cfg.ibot.loss_weight

        # Local loss reweighting
        if self.cfg.dino.reweight_dino_local_loss:
            iter_per_epoch = cfg.train.OFFICIAL_EPOCH_LENGTH
            total_iterations = iter_per_epoch * cfg.optim.epochs
            schedule_cfg = cfg.dino.local_loss_weight_schedule
            self.dino_local_loss_schedule = linear_warmup_cosine_decay(
                start=schedule_cfg.start,
                peak=schedule_cfg.peak,
                end=schedule_cfg.end,
                warmup_iterations=iter_per_epoch * schedule_cfg.warmup_epochs,
                total_iterations=total_iterations,
                cosine_iterations=(
                    iter_per_epoch * schedule_cfg.cosine_epochs if "cosine_epochs" in schedule_cfg else None
                ),
            )

        # Gram
        self.gram_use_loss = self.cfg.gram.use_loss
        self.gram_ema_teacher = False
        self.has_gram_teacher = False
        self.gram_teacher_initialized = False
        if self.gram_use_loss:
            # Gram regularization
            self.gram_loss = GramLoss(
                apply_norm=self.cfg.gram.normalized,
                remove_only_teacher_neg=self.cfg.gram.remove_only_teacher_neg,
                remove_neg=self.cfg.gram.remove_neg,
            )
            # Construct gram teacher
            self.has_gram_teacher = True if not cfg.gram.ema_teacher else False
            if self.has_gram_teacher:
                self.gram_teacher = nn.ModuleDict(gram_model_dict)
                self.gram_teacher.requires_grad_(False)
                logger.info(f"Gram teacher parameter at init: {next(self.gram_teacher.named_parameters())}")
            else:
                self.gram_teacher = None

            self.gram_loss_weight = self.cfg.gram.loss_weight
            if self.cfg.gram.get("loss_weight_schedule"):
                iter_per_epoch = cfg.train.OFFICIAL_EPOCH_LENGTH
                total_iterations = iter_per_epoch * cfg.optim.epochs
                schedule_cfg = self.cfg.gram.loss_weight_schedule
                self.gram_loss_schedule = linear_warmup_cosine_decay(
                    start=schedule_cfg.start,
                    peak=schedule_cfg.peak,
                    end=schedule_cfg.end,
                    warmup_iterations=iter_per_epoch * schedule_cfg.warmup_epochs,
                    total_iterations=total_iterations,
                    cosine_iterations=(
                        iter_per_epoch * schedule_cfg.cosine_epochs if "cosine_epochs" in schedule_cfg else None
                    ),
                )
                logger.info(f"Applying gram loss weight schedule instead of `cfg.gram.loss_weight`: {schedule_cfg}")
            else:
                self.gram_loss_schedule = None
            self.gram_ema_teacher = self.cfg.gram.ema_teacher  # If true use the EMA_teacher as gram_teacher
            self.gram_ckpt = self.cfg.gram.ckpt  # Checkpoint to the first gram teacher model
            self.gram_img_level = self.cfg.gram.img_level  # Apply the loss on the image, if false on the batch
            self.gram_tokens_used = self.cfg.gram.tokens_used  # Any value in ["all", "masked", "unmasked"]
            # Update the teacher frequently
            self.gram_rep_update = self.cfg.gram.rep_update  # bool, if yes the gram teacher will be updated at the freq
            self.gram_update_frequency = self.cfg.gram.update_frequency  # defined by this var update_frequency
            self.gram_it_first_update = self.cfg.gram.it_first_update  # after iteration it_first_update is passed.
            self.gram_it_load_ema_teacher = (
                self.cfg.gram.it_load_ema_teacher
            )  # after iteration it_load_ema the ema teacher is loaded into the gram teacher
            self.gram_compute_stats = self.cfg.gram.compute_stats  # whether to compute auxiliary stats
            self.gram_params_lists = None

            if self.gram_ema_teacher and self.gram_ckpt is not None:
                raise ValueError(
                    "Cannot use both `gram.ema_teacher` and `gram.ckpt` at the same time. Please set one of them to False."
                )
            if self.gram_ckpt is None and self.gram_it_load_ema_teacher < 0:
                raise ValueError(
                    "If no gram checkpoint is provided, `gram.it_load_ema_teacher` must be set to a non-negative value."
                )

            assert not (self.gram_ema_teacher and self.gram_rep_update)
            assert self.gram_tokens_used in ["all", "masked", "unmasked"]
            # Currently using masked/unmasked not handle at the image-level
            if self.gram_tokens_used in ["masked", "unmasked"]:
                assert self.gram_img_level is False

            logger.info("OPTIONS -- GRAM")
            logger.info(f"OPTIONS -- GRAM -- loss_weight: {cfg.gram.loss_weight}")
            logger.info(f"OPTIONS -- GRAM -- ema teacher: {cfg.gram.ema_teacher}")
            logger.info(f"OPTIONS -- GRAM -- ckpt: {cfg.gram.ckpt}")
            if self.cfg.gram.rep_update:
                logger.info(f"OPTIONS -- GRAM -- repeated update: {cfg.gram.rep_update}")
                logger.info(f"OPTIONS -- GRAM -- update freq: {cfg.gram.update_frequency}")
                logger.info(f"OPTIONS -- GRAM -- iteration first update: {cfg.gram.it_first_update}")

            logger.info(f"OPTIONS -- GRAM -- tokens_used: {cfg.gram.tokens_used}")
            logger.info(f"OPTIONS -- GRAM -- apply normalization: {cfg.gram.normalized}")
            logger.info(f"OPTIONS -- GRAM -- img_level: {cfg.gram.img_level}")
            logger.info(f"OPTIONS -- GRAM -- remove_neg: {cfg.gram.remove_neg}")
            logger.info(f"OPTIONS -- GRAM -- remove_only_teacher_neg: {cfg.gram.remove_only_teacher_neg}")

            if cfg.crops.gram_teacher_crops_size is None and self.has_gram_teacher:
                raise ValueError("cfg.crops.gram_teacher_crops_size must be set to use gram loss")
            if cfg.crops.gram_teacher_crops_size is not None and self.gram_ema_teacher:
                raise ValueError("cfg.crops.gram_teacher_crops_size shoud be None when gram.ema_teacher=True")

            self.student_crop_size = cfg.crops.global_crops_size
            self.gram_global_teacher_resize_method = cfg.gram.global_teacher_resize_method
            self.gram_global_teacher_resize_antialias = cfg.gram.global_teacher_resize_antialias
            logger.info(f"OPTIONS -- global crops student/teacher size: {self.student_crop_size}")
            logger.info(f"OPTIONS -- global crops GRAM teacher size: {cfg.crops.gram_teacher_crops_size}")
            logger.info(f"OPTIONS -- global crops GRAM teacher resize method: {cfg.gram.global_teacher_resize_method}")
            logger.info(
                f"OPTIONS -- global crops GRAM teacher resize antialias: {cfg.gram.global_teacher_resize_antialias}"
            )

    def _get_head_class(self):
        return CAMHead

    def _build_memory_banks(self, cfg) -> None:
        gm = cfg.global_memory
        self.class_memory = Memory(
            K=gm.memory_size,
            partition_size=gm.partition_size,
            num_tasks=gm.num_tasks,
            out_dim=gm.head_bottleneck_dim,
            target_update_size=gm.target_update_size,
            routing_mode=gm.get("routing_mode", "dustbin_uot"),
            routing_space=gm.get("routing_space", "post_head"),
            routing_dim=self.embed_dim if gm.get("routing_space", "post_head") == "pre_head" else None,
            eviction_mode=gm.get("eviction_mode", "clock"),
            refinement_ratio=gm.refinement_ratio,
            refinement_momentum=gm.refinement_momentum,
            threshold_initial=gm.threshold_initial,
            threshold_min=gm.get("threshold_min", 0.0),
            threshold_max=gm.get("threshold_max", 0.99),
            adapt_dustbin=gm.get("adapt_dustbin", gm.get("refinement_update", True)),
            ot_eps=gm.get("ot_eps", 0.02),
            ot_reg_m=gm.get("ot_reg_m", 0.5),
            ot_iters=gm.get("ot_iters", 5),
            ot_topk=gm.get("ot_topk", 16),
            ot_slot_capacity=gm.get("ot_slot_capacity", 4.0),
            max_age_multiplier=gm.get("max_age_multiplier", 4.0),
            clock_hit_threshold=gm.get("clock_hit_threshold", 0.25),
            apply_centroid_refinement=gm.get("apply_centroid_refinement", True),
            skip_refined_insertion=gm.get("skip_refined_insertion", True),
            teacher_target_norm=gm.get("teacher_target_norm", "sinkhorn_knopp"),
            refinement_update=gm.get("refinement_update", True),
            k_winners=gm.get("k_winners", 5),
        )

        lm = cfg.local_memory
        self.patch_memory = Memory(
            K=lm.memory_size,
            partition_size=lm.partition_size,
            num_tasks=lm.num_tasks,
            out_dim=lm.head_bottleneck_dim,
            target_update_size=lm.target_update_size,
            routing_mode=lm.get("routing_mode", "dustbin_uot"),
            eviction_mode=lm.get("eviction_mode", "clock"),
            refinement_ratio=lm.refinement_ratio,
            refinement_momentum=lm.refinement_momentum,
            threshold_initial=lm.threshold_initial,
            threshold_min=lm.get("threshold_min", 0.0),
            threshold_max=lm.get("threshold_max", 0.99),
            adapt_dustbin=lm.get("adapt_dustbin", lm.get("refinement_update", True)),
            ot_eps=lm.get("ot_eps", 0.02),
            ot_reg_m=lm.get("ot_reg_m", 0.5),
            ot_iters=lm.get("ot_iters", 5),
            ot_topk=lm.get("ot_topk", 16),
            ot_slot_capacity=lm.get("ot_slot_capacity", 4.0),
            max_age_multiplier=lm.get("max_age_multiplier", 3.0),
            clock_hit_threshold=lm.get("clock_hit_threshold", 0.25),
            apply_centroid_refinement=lm.get("apply_centroid_refinement", True),
            skip_refined_insertion=lm.get("skip_refined_insertion", True),
            teacher_target_norm=lm.get("teacher_target_norm", "sinkhorn_knopp"),
            refinement_update=lm.get("refinement_update", True),
            k_winners=lm.get("k_winners", 5),
        )

    def _init_memory_banks(self, device: torch.device) -> None:
        self.class_memory.init_weights()
        self.patch_memory.init_weights()
        self.class_memory.to(device)
        self.patch_memory.to(device)

    def _setup_distillation(self):
        logger.info(f"Performing distillation from {self.cfg.distillation.full_cfg_path}")

        default_cfg = get_default_config()
        distillation_cfg = OmegaConf.load(self.cfg.distillation.full_cfg_path)
        distillation_cfg = OmegaConf.merge(default_cfg, distillation_cfg)

        assert distillation_cfg.ibot.separate_head is True
        assert distillation_cfg.ibot.head_n_prototypes == self.cfg.ibot.head_n_prototypes, (
            f"{distillation_cfg.ibot.head_n_prototypes} != {self.cfg.ibot.head_n_prototypes}"
        )
        assert distillation_cfg.dino.head_n_prototypes == self.cfg.dino.head_n_prototypes, (
            f"{distillation_cfg.dino.head_n_prototypes} != {self.cfg.dino.head_n_prototypes}"
        )
        assert distillation_cfg.student.patch_size == self.cfg.student.patch_size

        teacher_model_dict = dict()

        backbone, embed_dim = build_model_from_cfg(distillation_cfg, only_teacher=True)
        teacher_model_dict["backbone"] = backbone

        teacher_model_dict["cam_head"] = CAMHead(
            in_dim=embed_dim,
            out_dim=distillation_cfg.dino.head_n_prototypes,
            hidden_dim=distillation_cfg.dino.head_hidden_dim,
            bottleneck_dim=distillation_cfg.dino.head_bottleneck_dim,
            nlayers=distillation_cfg.dino.head_nlayers,
            learnable_logit_scale=distillation_cfg.dino.get("head_learnable_logit_scale", False),
            logit_scale_init=distillation_cfg.dino.get("head_logit_scale_init", 1.0),
            logit_scale_min=distillation_cfg.dino.get("head_logit_scale_min", 0.5),
            logit_scale_max=distillation_cfg.dino.get("head_logit_scale_max", 2.5),
        )
        teacher_model_dict["ibot_head"] = CAMHead(
            in_dim=embed_dim,
            out_dim=distillation_cfg.ibot.head_n_prototypes,
            hidden_dim=distillation_cfg.ibot.head_hidden_dim,
            bottleneck_dim=distillation_cfg.ibot.head_bottleneck_dim,
            nlayers=distillation_cfg.ibot.head_nlayers,
            learnable_logit_scale=distillation_cfg.ibot.get("head_learnable_logit_scale", False),
            logit_scale_init=distillation_cfg.ibot.get("head_logit_scale_init", 1.0),
            logit_scale_min=distillation_cfg.ibot.get("head_logit_scale_min", 0.5),
            logit_scale_max=distillation_cfg.ibot.get("head_logit_scale_max", 2.5),
        )
        self.teacher = nn.ModuleDict(teacher_model_dict)

    def init_weights(self) -> None:
        print("model.init_weights()")
        # All weights are set to `nan` to ensure we initialize everything explicitly
        self.student.backbone.init_weights()
        self.student.cam_head.init_weights()
        self.student.ibot_head.init_weights()
        self.dino_loss.init_weights()
        self.ibot_patch_loss.init_weights()

        device = next(self.student.parameters()).device
        self._init_memory_banks(device)

        self.model_ema.load_state_dict(self.student.state_dict())
        if self.has_gram_teacher:
            if self.gram_ckpt is not None:
                logger.info(f"Loading pretrained weights from {self.gram_ckpt}")
                init_fsdp_model_from_checkpoint(
                    self.gram_teacher,
                    self.gram_ckpt,
                    skip_load_keys=[
                        "cam_head",
                        "ibot_head",
                        "dino_loss.center",
                        "ibot_patch_loss.center",
                    ],
                    keys_not_sharded=["backbone.rope_embed.periods", "qkv.bias_mask"],
                    process_group=distributed.get_default_process_group(),
                )
                self.gram_teacher_initialized = True
            else:
                raise ValueError(f"Provide a correct path to {self.gram_ckpt}")
            self.gram_teacher.requires_grad_(False)
            self.gram_teacher.eval()
        if self.cfg.student.resume_from_teacher_chkpt:
            logger.info(f"Loading pretrained weights from {self.cfg.student.resume_from_teacher_chkpt}")
            init_fsdp_model_from_checkpoint(
                self.student,
                self.cfg.student.resume_from_teacher_chkpt,
                skip_load_keys=["dino_loss.center", "ibot_patch_loss.center"],
                keys_not_sharded=["backbone.rope_embed.periods", "qkv.bias_mask"],
                process_group=distributed.get_process_subgroup(),
            )
            self.model_ema.load_state_dict(self.student.state_dict())
        if self.cfg.distillation.enabled:
            if self.cfg.distillation.checkpoint_path != "ignore":
                logger.info(f"Loading teacher to distil from : {self.cfg.distillation.checkpoint_path}")
                init_fsdp_model_from_checkpoint(
                    self.teacher,
                    self.cfg.distillation.checkpoint_path,
                    skip_load_keys=["dino_loss.center", "ibot_patch_loss.center"],
                    keys_not_sharded=["backbone.rope_embed.periods", "qkv.bias_mask"],
                    process_group=distributed.get_default_process_group(),
                )
            else:
                logger.info("Init teacher to distil from, used for testing purpose only")
                self.teacher.backbone.init_weights()
                self.teacher.cam_head.init_weights()
                self.teacher.ibot_head.init_weights()
            logger.info(f"Performing distillation from: {self.teacher}")

    def forward_backward(
        self, data, *, teacher_temp, iteration=0, **ignored_kwargs
    ) -> tuple[Tensor, dict[str, float | Tensor]]:
        del ignored_kwargs
        metrics_dict = {}

        # Shapes
        n_global_crops = 2
        n_local_crops = self.n_local_crops  # self.cfg.crops.local_crops_number
        B = data["collated_local_crops"].shape[0] // n_local_crops
        assert data["collated_global_crops"].shape[0] == n_global_crops * B
        metrics_dict["local_batch_size"] = B
        metrics_dict["global_batch_size"] = data["global_batch_size"]
        image_targets = data["class_targets"].cuda(non_blocking=True)

        global_crops = data["collated_global_crops"].cuda(non_blocking=True)
        local_crops = data["collated_local_crops"].cuda(non_blocking=True)
        masks = data["collated_masks"].cuda(non_blocking=True)
        mask_indices_list = data["mask_indices_list"].cuda(non_blocking=True)
        masks_weight = data["masks_weight"].cuda(non_blocking=True)
        n_masked_patches_tensor = data["n_masked_patches"].cuda(non_blocking=True)

        if self.has_gram_teacher:
            assert "collated_gram_teacher_crops" in data, (
                "no gram teacher crops in the data, have you set cfg.crops.gram_teacher_crops_size?"
            )
            gram_teacher_crops = data["collated_gram_teacher_crops"].cuda(non_blocking=True)
        else:
            gram_teacher_crops = None

        # Teacher output (will trigger an all-gather to unshard)
        teacher_global = self.get_teacher_output(
            global_crops.unflatten(0, (n_global_crops, B)),
            teacher_temp=teacher_temp,
            n_masked_patches_tensor=n_masked_patches_tensor,
            mask_indices_list=mask_indices_list,
            upperbound=data["upperbound"],
        )
        # teacher_global['cls_after_head'] torch.Size([2, 256, 256])
        # teacher_global['masked_patch_after_head'] torch.Size([14965, 256])
        # print("teacher_global['cls_after_head']", teacher_global["cls_after_head"].shape)
        # print("teacher_global['masked_patch_after_head']", teacher_global["masked_patch_after_head"].shape)


        # student_global['cls_after_head'] torch.Size([2, 256, 256])
        # student_global['masked_patch_after_head'] torch.Size([14965, 256])
        # student_local['cls_after_head'] torch.Size([8, 256, 256])
        # Student output (will trigger an all-gather to unshard)
        student_global, student_local = self.get_student_output(
            global_crops=global_crops.unflatten(0, (n_global_crops, B)),
            local_crops=local_crops.unflatten(0, (n_local_crops, B)),
            upperbound=data["upperbound"],
            masks=masks,
            mask_indices_list=mask_indices_list,
        )
        # print("student_global['cls_after_head']", student_global["cls_after_head"].shape)
        # print("student_global['masked_patch_after_head']", student_global["masked_patch_after_head"].shape)
        # print("student_local['cls_after_head']", student_local["cls_after_head"].shape)

        # Gram output
        if self.gram_use_loss:
            gram_global = self.get_gram_teacher_output(
                gram_teacher_crops.unflatten(0, (n_global_crops, B)) if gram_teacher_crops is not None else None,
                masks=masks,
                teacher_global=teacher_global,
                student_global=student_global,
                student_global_crops_size=global_crops.shape[-1],
            )
        else:
            gram_global = {}

        # Compute losses and backprop
        loss_accumulator, loss_dict = self.compute_losses(
            teacher_global=teacher_global,
            student_global=student_global,
            student_local=student_local,
            gram_global=gram_global,
            masks=masks,
            mask_indices_list=mask_indices_list,
            masks_weight=masks_weight,
            iteration=iteration,
            teacher_temp=teacher_temp,
            image_targets=image_targets
        )

        self.backprop_loss(loss_accumulator)

        # Return total weighted loss and a dict of metrics to log
        return loss_accumulator, metrics_dict | loss_dict

    @torch.no_grad()
    def get_teacher_output(
        self,
        images,
        *,
        upperbound,
        mask_indices_list,
        teacher_temp,
        n_masked_patches_tensor,
    ):
        n_crops, B, rgb, H, W = images.shape
        images = images.flatten(0, 1)

        backbone_out = self.teacher.backbone(images, is_training=True)
        cls = backbone_out["x_norm_clstoken"]  # [n_crops * B, D]
        reg = backbone_out["x_storage_tokens"]  # [n_crops * B, R, D]
        ibot_patch = backbone_out["x_norm_patchtokens"]  # [n_crops * B, P, D]

        # IBOT head only on patches that are masked for the student
        buffer = torch.index_select(ibot_patch.flatten(0, 1), dim=0, index=mask_indices_list)
        masked_patch_after_head, patch_logit_scale = self.teacher.ibot_head(buffer, return_logit_scale=True)

        # DINO head on CLS tokens
        cls_after_head, cls_logit_scale = self.teacher.cam_head(cls, return_logit_scale=True)  # [n_crops * B, K]

        return {
            "cls_pre_head": cls.unflatten(0, [n_crops, B]),  # [n_crops, B, D]
            "reg_pre_head": reg.unflatten(0, [n_crops, B]),  # [n_crops, B, R, D]
            "patch_pre_head": ibot_patch.unflatten(0, [n_crops, B]),  # [n_crops, B, P, D]
            "cls_after_head": cls_after_head.unflatten(0, [n_crops, B]),  # [n_crops, B, K]
            "cls_logit_scale": cls_logit_scale,
            "masked_patch_after_head": masked_patch_after_head,
            "patch_logit_scale": patch_logit_scale,
        }

    def get_gram_teacher_output(self, images, *, masks, teacher_global, student_global, student_global_crops_size):
        # Get student patch features
        student_patches = student_global["patch_pre_head"].flatten(0, 1)  # [n_crops * B, P, D]

        # Get gram targets
        if self.gram_ema_teacher:
            teacher_patches = teacher_global["patch_pre_head"].flatten(0, 1)  # [n_crops * B, P, D]
        else:
            if not self.gram_teacher_initialized:
                raise ValueError("Gram teacher has not been initialized. Load a checkpoint or from the EMA teacher.")
            n_crops, B, rgb, H, W = images.shape
            images = images.flatten(0, 1)  # [n_crops * B, rgb, H, W]

            with torch.no_grad():
                backbone_out = self.gram_teacher.backbone(images, is_training=True)
            teacher_patches = backbone_out["x_norm_patchtokens"]  # [n_crops * B, P_T, D]

            # Downsample Gram teacher features if needed
            if teacher_patches.shape[1] != student_patches.shape[1]:
                N = H // self.cfg.student.patch_size
                assert teacher_patches.shape[1] == N**2
                N_student = student_global_crops_size // self.cfg.student.patch_size
                assert student_patches.shape[1] == N_student**2
                patches_hw = teacher_patches.transpose(-2, -1).unflatten(-1, (N, N))  # [n_crops * B, D, N, N]
                patches_hw = torch.nn.functional.interpolate(
                    patches_hw,
                    size=(N_student, N_student),
                    mode=self.gram_global_teacher_resize_method,
                    align_corners=False,
                    antialias=self.gram_global_teacher_resize_antialias,
                )
                teacher_patches = patches_hw.flatten(-2, -1).transpose(
                    -2, -1
                )  # [n_crops * B, N_student * N_student, D]
                assert teacher_patches.shape == student_patches.shape

        # Select the patches to be considered in the loss
        orig_student_patches = student_patches
        orig_teacher_patches = teacher_patches
        if self.gram_tokens_used == "masked":
            student_patches = student_patches[masks]
            teacher_patches = teacher_patches[masks]
        elif self.gram_tokens_used == "unmasked":
            student_patches = student_patches[~masks]
            teacher_patches = teacher_patches[~masks]

        return {
            "student_patches": student_patches,  # [n_crops * B, P, D] or [n_selected_patches, D]
            "teacher_patches": teacher_patches,  # [n_crops * B, P, D] or [n_selected_patches, D]
            # Unmasked patches, for computing statistics
            "orig_student_patches": orig_student_patches,  # [n_crops * B, P, D]
            "orig_teacher_patches": orig_teacher_patches,  # [n_crops * B, P, D]
        }

    def get_student_output(self, *, global_crops, local_crops, upperbound, masks, mask_indices_list):
        n_global_crops, B, rgb, H, W = global_crops.shape
        n_local_crops, B, rgb, H, W = local_crops.shape

        global_crops = global_crops.flatten(0, 1)

        # Forward global and local crops through the student backbone jointly
        global_out, local_out = self.student.backbone(
            [global_crops, local_crops.flatten(0, 1)],
            masks=[masks if not self.is_distillation_enabled else None, None],
            is_training=True,
        )
        g_cls, g_reg, g_patch = (
            global_out["x_norm_clstoken"],
            global_out["x_storage_tokens"],
            global_out["x_norm_patchtokens"],
        )
        l_cls, l_reg, l_patch = (
            local_out["x_norm_clstoken"],
            local_out["x_storage_tokens"],
            local_out["x_norm_patchtokens"],
        )

        # IBOT head only on masked patches
        masked_patches_pre_head = torch.index_select(g_patch.flatten(0, 1), dim=0, index=mask_indices_list)
        global_masked_patch_after_head, patch_logit_scale = self.student.ibot_head(
            masked_patches_pre_head, return_logit_scale=True
        )

        # DINO head on CLS tokens (all in one pass)
        buffer = [
            g_cls,  # [n_global_crops * B, D]
            l_cls,  # [n_local_crops * B, D]
        ]
        sizes = [x.shape[0] for x in buffer]
        buffer = torch.cat(buffer, dim=0)  # [n_global_crops * B + n_local_crops * B, D]
        buffer, cls_logit_scale = self.student.cam_head(buffer, return_logit_scale=True)
        buffer = torch.split_with_sizes(buffer, sizes, dim=0)

        global_out = {
            "cls_pre_head": g_cls.unflatten(0, [n_global_crops, B]),  # [n_global_crops, B, D]
            "reg_pre_head": g_reg.unflatten(0, [n_global_crops, B]),  # [n_global_crops, B, R, D]
            "patch_pre_head": g_patch.unflatten(0, [n_global_crops, B]),  # [n_global_crops, B, P, D]
            "cls_after_head": buffer[0].unflatten(0, [n_global_crops, B]),  # [n_global_crops, B, K],
            "cls_logit_scale": cls_logit_scale,
            "masked_patch_after_head": global_masked_patch_after_head,  # [n_masked_patches, K]
            "masked_patch_pre_head": masked_patches_pre_head,  # [n_masked_patches, D]
            "patch_logit_scale": patch_logit_scale,
        }
        local_out = {
            "cls_pre_head": l_cls.unflatten(0, [n_local_crops, B]),  # [n_local_crops, B, D]
            "reg_pre_head": l_reg.unflatten(0, [n_local_crops, B]),  # [n_local_crops, B, R, D]
            "patch_pre_head": l_patch.unflatten(0, [n_local_crops, B]),  # [n_local_crops, B, P, D]
            "cls_after_head": buffer[1].unflatten(0, [n_local_crops, B]),  # [n_local_crops, B, K],
            "cls_logit_scale": cls_logit_scale,
        }

        return global_out, local_out

    def compute_losses(
        self,
        *,
        teacher_global,
        student_global,
        student_local,
        gram_global,
        masks,
        mask_indices_list,
        masks_weight,
        iteration,
        teacher_temp,
        image_targets
    ):
        n_global_crops = student_global["cls_after_head"].shape[0]
        n_local_crops = student_local["cls_after_head"].shape[0]
        loss_dict = {}
        loss_accumulator = 0.0

        # Loss scales like in DINOv2, these are multiplied with the loss weights from the config
        dino_global_terms = (
            n_global_crops * (n_global_crops - 1) if self.dino_global_ignore_diagonal else n_global_crops**2
        )
        dino_local_terms = n_global_crops * n_local_crops
        dino_global_scale = dino_global_terms / (dino_global_terms + dino_local_terms)
        dino_local_scale = dino_local_terms / (dino_global_terms + dino_local_terms)
        koleo_scale = n_global_crops

        # DINO local loss: compare post-head CLS tokens: student(local crops) vs. teacher(global crops)
        # print("---- (local) self.dino_loss expected shapes ----")
        # print("""student_local["cls_after_head"]:""", student_local["cls_after_head"].shape)
        # print("""teacher_global["cls_centered"]:""", teacher_global["cls_centered"].shape)
        # print("----------")
        # ---- (local) self.dino_loss expected shapes ----
        # student_local["cls_after_head"]: torch.Size([8, 256, 65536])
        # teacher_global["cls_centered"]: torch.Size([2, 256, 65536])
        # ----------

        s_cls_scale = student_global.get("cls_logit_scale")
        t_cls_scale = teacher_global.get("cls_logit_scale")
        s_patch_scale = student_global.get("patch_logit_scale")
        t_patch_scale = teacher_global.get("patch_logit_scale")
        if self.cfg.dino.get("head_learnable_logit_scale", False) and s_cls_scale is not None:
            loss_dict["dino_logit_scale"] = s_cls_scale.detach()
        if self.cfg.ibot.get("head_learnable_logit_scale", False) and s_patch_scale is not None:
            loss_dict["ibot_logit_scale"] = s_patch_scale.detach()

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            student_local_cls_after_memory_list, teacher_dino_cls_after_memory_list = self.class_memory.forward_global(
                student_local['cls_after_head'],
                teacher_global["cls_after_head"],
                student_temp=0.1,
                teacher_temp=teacher_temp,
                update_memory=False,
                student_logit_scale=s_cls_scale,
                teacher_logit_scale=t_cls_scale,
            )

        dino_local_crops_loss = 0
        for student_local_cls_after_memory, teacher_dino_cls_after_memory in zip(student_local_cls_after_memory_list, teacher_dino_cls_after_memory_list):
            # print("student_local_cls_after_memory:", student_local_cls_after_memory.shape)
            # print("teacher_dino_cls_after_memory:", teacher_dino_cls_after_memory.shape)
            local_crops_loss = self.dino_loss(
                student_logits=student_local_cls_after_memory,
                teacher_probs=teacher_dino_cls_after_memory,
            )
            dino_local_crops_loss += local_crops_loss
        
        dino_local_crops_loss /= len(student_local_cls_after_memory_list)
        loss_dict["dino_local_crops_loss"] = dino_local_crops_loss

        # Reweighting of DINO loss
        if self.cfg.dino.reweight_dino_local_loss:
            local_weight = self.dino_local_loss_schedule[iteration]
        else:
            local_weight = 1.0

        loss_dict["dino_local_loss_weight"] = local_weight
        loss_accumulator += self.dino_loss_weight * dino_local_scale * local_weight * dino_local_crops_loss

        # DINO global loss: compare post-head CLS tokens: student(global crops) vs. teacher(global crops)
        # print("---- (global) self.dino_loss expected shapes ----")
        # print("""student_global["cls_after_head"]:""", student_global["cls_after_head"].shape)
        # print("""teacher_global["cls_centered"]:""", teacher_global["cls_centered"].shape)
        # print("----------")
        # ---- (global) self.dino_loss expected shapes ----
        # student_global["cls_after_head"]: torch.Size([2, 256, 65536])
        # teacher_global["cls_centered"]: torch.Size([2, 256, 65536])
        # ----------

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            student_global_cls_after_memory_list, teacher_dino_cls_after_memory_list = self.class_memory.forward_global(
                student_global['cls_after_head'],
                teacher_global["cls_after_head"],
                student_temp=0.1,
                teacher_temp=teacher_temp,
                update_memory=True,
                true_labels=image_targets,
                teacher_routing_embeds=teacher_global["cls_pre_head"],
                student_logit_scale=s_cls_scale,
                teacher_logit_scale=t_cls_scale,
            )

        dino_global_crops_loss = 0
        for student_global_cls_after_memory, teacher_dino_cls_after_memory in zip(student_global_cls_after_memory_list, teacher_dino_cls_after_memory_list):
            # print("student_global_cls_after_memory:", student_global_cls_after_memory.shape)
            # print("teacher_dino_cls_after_memory", teacher_dino_cls_after_memory.shape)
            global_crops_loss = self.dino_loss(
                student_logits=student_global_cls_after_memory,
                teacher_probs=teacher_dino_cls_after_memory,
                ignore_diagonal=self.dino_global_ignore_diagonal,
            )
            dino_global_crops_loss += global_crops_loss

        dino_global_crops_loss /= len(student_global_cls_after_memory_list)
        loss_dict["dino_global_crops_loss"] = dino_global_crops_loss
        loss_accumulator += self.dino_loss_weight * dino_global_scale * dino_global_crops_loss

        # Koleo: regularize pre-head CLS tokens of student(global crops)
        koleo_loss = sum(self.koleo_loss(x) for x in student_global["cls_pre_head"]) / n_global_crops
        loss_dict["koleo_loss"] = koleo_loss
        loss_accumulator += self.dino_koleo_loss_weight * koleo_scale * koleo_loss


        # print("---- self.ibot_patch_loss expected shapes ----")
        # print("""student_global["masked_patch_after_head"]:""", student_global["masked_patch_after_head"].shape)
        # print("""teacher_global["masked_patch_centered"]:""", teacher_global["masked_patch_centered"].shape)
        # print("masks:", masks.shape)
        # print("----------")
        # ---- self.ibot_patch_loss expected shapes ----
        # student_global["masked_patch_after_head"]: torch.Size([14965, 65536])
        # teacher_global["masked_patch_centered"]: torch.Size([14965, 65536])
        # masks: torch.Size([512, 196])
        # ----------

        # assert student_global["masked_patch_after_head"].shape == teacher_global["masked_patch_after_head"].shape
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            student_global_masked_patch_after_memory_list, masked_teacher_ibot_after_memory_list = self.patch_memory.forward_local(
                student_global["masked_patch_after_head"],
                teacher_global["masked_patch_after_head"],
                student_temp=0.1,
                teacher_temp=teacher_temp,
                student_logit_scale=s_patch_scale,
                teacher_logit_scale=t_patch_scale,
            )

        ibot_patch_loss = 0
        for student_global_masked_patch_after_memory, masked_teacher_ibot_after_memory in zip(student_global_masked_patch_after_memory_list, masked_teacher_ibot_after_memory_list):
            # print("student_global_masked_patch_after_memory:", student_global_masked_patch_after_memory.shape)
            # print("masked_teacher_ibot_after_memory", masked_teacher_ibot_after_memory.shape)
            # IBOT loss
            patch_loss = self.ibot_patch_loss.forward_masked(
                student_global_masked_patch_after_memory,
                masked_teacher_ibot_after_memory,
                student_masks_flat=masks,
                n_masked_patches=mask_indices_list.shape[0],
                masks_weight=masks_weight,
            )
            ibot_patch_loss += patch_loss

        ibot_patch_loss /= len(student_global_masked_patch_after_memory_list)
        loss_dict["ibot_loss"] = ibot_patch_loss
        loss_accumulator += self.ibot_loss_weight * ibot_patch_loss

        # Gram loss
        # if self.gram_use_loss:
        #     gram_loss = self.gram_loss(
        #         gram_global["student_patches"],
        #         gram_global["teacher_patches"],
        #         img_level=self.gram_img_level,
        #     )

        #     if self.gram_loss_schedule is not None:
        #         gram_loss_weight = self.gram_loss_schedule[iteration]
        #     else:
        #         gram_loss_weight = self.gram_loss_weight

        #     loss_dict["gram_loss_weight"] = gram_loss_weight
        #     loss_accumulator += gram_loss * gram_loss_weight
        #     loss_dict["gram_loss"] = gram_loss

        #     if self.gram_compute_stats:
        #         with torch.no_grad():
        #             # Save stats over masked / unmasked tokens
        #             gram_loss_masked = self.gram_loss(
        #                 gram_global["orig_student_patches"][masks].detach(),
        #                 gram_global["orig_teacher_patches"][masks],
        #                 img_level=False,
        #             )
        #             loss_dict["stats_only/masked_gram_loss"] = gram_loss_masked
        #             gram_loss_unmasked = self.gram_loss(
        #                 gram_global["orig_student_patches"][~masks].detach(),
        #                 gram_global["orig_teacher_patches"][~masks],
        #                 img_level=False,
        #             )
        #             loss_dict["stats_only/unmasked_gram_loss"] = gram_loss_unmasked

        return loss_accumulator, loss_dict

    @torch.no_grad()
    def gram_load_ema_teacher(self):
        if self.has_gram_teacher:
            skip_load_prefixes = ["cam_head.", "ibot_head."]
            self.gram_teacher.load_state_dict(
                {
                    k: v
                    for k, v in self.model_ema.state_dict().items()
                    if not any(k.startswith(prefix) for prefix in skip_load_prefixes)
                }
            )
            self.gram_teacher.requires_grad_(False)
            self.gram_teacher.eval()
            self.gram_teacher_initialized = True

    def train(self):
        super().train()
        self.teacher.eval()
        if self.has_gram_teacher:
            self.gram_teacher.eval()

    def forward(self, inputs):
        raise NotImplementedError

    def backprop_loss(self, loss):
        loss.backward()

    def update_ema(self, m):
        if self.ema_params_lists is None:
            student_param_list = []
            teacher_param_list = []
            for k in self.student.keys():
                for ms, mt in zip(self.student[k].parameters(), self.model_ema[k].parameters()):
                    student_param_list += [ms]
                    teacher_param_list += [mt]
            self.ema_params_lists = (student_param_list, teacher_param_list)
        else:
            student_param_list, teacher_param_list = self.ema_params_lists
        with torch.no_grad():
            torch._foreach_mul_(teacher_param_list, m)
            torch._foreach_add_(teacher_param_list, student_param_list, alpha=1 - m)

    def update_gram(self, m=0):
        if not self.has_gram_teacher:
            return
        logger.info("Updating gram teacher with teacher weights.")
        if self.gram_params_lists is None:
            teacher_param_list = []
            gramteacher_param_list = []
            for k in self.gram_teacher.keys():
                for mgt, mt in zip(self.gram_teacher[k].parameters(), self.teacher[k].parameters()):
                    gramteacher_param_list += [mgt]
                    teacher_param_list += [mt]
            self.gram_params_lists = (gramteacher_param_list, teacher_param_list)
        else:
            gramteacher_param_list, teacher_param_list = self.gram_params_lists

        with torch.no_grad():
            torch._foreach_mul_(gramteacher_param_list, m)
            torch._foreach_add_(gramteacher_param_list, teacher_param_list, alpha=1 - m)

    def build_data_augmentation_dino(self, cfg):
        return DataAugmentationDINO(
            cfg.crops.global_crops_scale,
            cfg.crops.local_crops_scale,
            cfg.crops.local_crops_number,
            global_crops_size=cfg.crops.global_crops_size,
            local_crops_size=cfg.crops.local_crops_size,
            gram_teacher_crops_size=cfg.crops.gram_teacher_crops_size,
            gram_teacher_no_distortions=cfg.crops.gram_teacher_no_distortions,
            local_crops_subset_of_global_crops=cfg.crops.localcrops_subset_of_globalcrops,
            share_color_jitter=cfg.crops.share_color_jitter,
            horizontal_flips=cfg.crops.horizontal_flips,
            mean=cfg.crops.rgb_mean,
            std=cfg.crops.rgb_std,
        )

    def get_maybe_fused_params_for_submodel(self, m: nn.Module):
        params_groups = get_params_groups_with_decay_fsdp(
            model=m,
            lr_decay_rate=self.cfg.optim.layerwise_decay,
            patch_embed_lr_mult=self.cfg.optim.patch_embed_lr_mult,
            cam_head_wd_multiplier=self.cfg.optim.cam_head_wd_multiplier,
        )
        if self.cfg.optim.multi_tensor_optim:
            fused_params_groups = fuse_params_groups(params_groups)
            logger.info("fusing param groups")

            for g in fused_params_groups:
                g["foreach"] = True
                g["fused"] = True
            return fused_params_groups
        else:
            return params_groups

    def get_params_groups(self):
        all_params_groups = []
        for name, m in self.student.items():
            logger.info(f"Getting paramer groups for {name}")
            all_params_groups += self.get_maybe_fused_params_for_submodel(m)
        return all_params_groups

    def prepare_for_distributed_training(self) -> None:
        process_subgroup = distributed.get_process_subgroup()
        default_process_group = distributed.get_default_process_group()
        inference_only_models = [self.model_ema]
        inference_only_models_process_groups = [process_subgroup]
        if self.has_gram_teacher:
            inference_only_models.append(self.gram_teacher)
            inference_only_models_process_groups.append(default_process_group)
        if self.cfg.distillation.enabled:
            inference_only_models.append(self.teacher)
            inference_only_models_process_groups.append(default_process_group)
        ac_compile_parallelize(
            trained_model=self.student,
            inference_only_models=inference_only_models,
            cfg=self.cfg,
            trained_model_process_group=process_subgroup,
            inference_only_models_process_groups=inference_only_models_process_groups,
        )

    def broadcast_to_subgroups(self, tensor, over_dim, global_batch_size=None):
        """
        This is an operation that takes a tensor from the default process group, gathers it, stacks it, then scatters it within a smaller process subgroup
        """
        world_size = distributed.get_world_size()
        subgroup_size = distributed.get_subgroup_size()
        gathered = [torch.zeros_like(tensor) for _ in range(world_size)]

        torch.distributed.all_gather(gathered, tensor)
        catted = torch.cat(gathered, dim=over_dim)
        if global_batch_size is not None:
            catted = catted.narrow(dim=over_dim, start=0, length=global_batch_size)

        return catted.chunk(subgroup_size, dim=over_dim)[distributed.get_subgroup_rank()].clone()


class ParametricDINOMetaArch(CAMMetaArch):
    """Controlled Parametric DINOv3 baseline on the exact same ViT/RoPE/iBOT/KoLeo/FSDP2 scaffold.

    Replaces the external Class/Patch Memory banks with learnable prototype linear layers
    (`ParametricDINOHead`) and standard Sinkhorn-Knopp teacher centering.
    """

    def _get_head_class(self):
        return ParametricDINOHead

    def _build_memory_banks(self, cfg) -> None:
        del cfg

    def _init_memory_banks(self, device: torch.device) -> None:
        del device

    @torch.no_grad()
    def get_teacher_output(
        self,
        images,
        *,
        upperbound,
        mask_indices_list,
        teacher_temp,
        n_masked_patches_tensor,
    ):
        del upperbound
        n_crops, B, _rgb, _H, _W = images.shape
        images = images.flatten(0, 1)

        backbone_out = self.teacher.backbone(images, is_training=True)
        cls = backbone_out["x_norm_clstoken"]
        reg = backbone_out["x_storage_tokens"]
        ibot_patch = backbone_out["x_norm_patchtokens"]

        buffer = torch.index_select(ibot_patch.flatten(0, 1), dim=0, index=mask_indices_list)
        masked_patch_after_head = self.teacher.ibot_head(buffer)
        cls_after_head = self.teacher.cam_head(cls)

        cls_centered = self.dino_loss.sinkhorn_knopp_teacher(
            cls_after_head, teacher_temp=teacher_temp
        ).unflatten(0, (n_crops, B))
        masked_patch_centered = self.ibot_patch_loss.sinkhorn_knopp_teacher(
            masked_patch_after_head,
            teacher_temp=teacher_temp,
            n_masked_patches_tensor=n_masked_patches_tensor,
        )

        return {
            "cls_pre_head": cls.unflatten(0, [n_crops, B]),
            "reg_pre_head": reg.unflatten(0, [n_crops, B]),
            "patch_pre_head": ibot_patch.unflatten(0, [n_crops, B]),
            "cls_after_head": cls_after_head.unflatten(0, [n_crops, B]),
            "cls_centered": cls_centered,
            "masked_patch_centered": masked_patch_centered,
            "masked_patch_after_head": masked_patch_after_head,
        }

    def compute_losses(
        self,
        *,
        teacher_global,
        student_global,
        student_local,
        gram_global,
        masks,
        mask_indices_list,
        masks_weight,
        iteration,
        teacher_temp,
        image_targets,
    ):
        del gram_global, teacher_temp, image_targets
        n_global_crops = student_global["cls_after_head"].shape[0]
        n_local_crops = student_local["cls_after_head"].shape[0]
        loss_dict = {}
        loss_accumulator = 0.0

        dino_global_terms = (
            n_global_crops * (n_global_crops - 1) if self.dino_global_ignore_diagonal else n_global_crops**2
        )
        dino_local_terms = n_global_crops * n_local_crops
        dino_global_scale = dino_global_terms / (dino_global_terms + dino_local_terms)
        dino_local_scale = dino_local_terms / (dino_global_terms + dino_local_terms)
        koleo_scale = n_global_crops

        dino_local_crops_loss = self.dino_loss(
            student_logits=student_local["cls_after_head"],
            teacher_probs=teacher_global["cls_centered"],
        )
        loss_dict["dino_local_crops_loss"] = dino_local_crops_loss

        if self.cfg.dino.reweight_dino_local_loss:
            local_weight = self.dino_local_loss_schedule[iteration]
        else:
            local_weight = 1.0
        loss_dict["dino_local_loss_weight"] = local_weight
        loss_accumulator += self.dino_loss_weight * dino_local_scale * local_weight * dino_local_crops_loss

        dino_global_crops_loss = self.dino_loss(
            student_logits=student_global["cls_after_head"],
            teacher_probs=teacher_global["cls_centered"],
            ignore_diagonal=self.dino_global_ignore_diagonal,
        )
        loss_dict["dino_global_crops_loss"] = dino_global_crops_loss
        loss_accumulator += self.dino_loss_weight * dino_global_scale * dino_global_crops_loss

        koleo_loss = sum(self.koleo_loss(x) for x in student_global["cls_pre_head"]) / n_global_crops
        loss_dict["koleo_loss"] = koleo_loss
        loss_accumulator += self.dino_koleo_loss_weight * koleo_scale * koleo_loss

        ibot_patch_loss = self.ibot_patch_loss.forward_masked(
            student_global["masked_patch_after_head"],
            teacher_global["masked_patch_centered"],
            student_masks_flat=masks,
            n_masked_patches=mask_indices_list.shape[0],
            masks_weight=masks_weight,
        )
        loss_dict["ibot_loss"] = ibot_patch_loss
        loss_accumulator += self.ibot_loss_weight * ibot_patch_loss

        return loss_accumulator, loss_dict
