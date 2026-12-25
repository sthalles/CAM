# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This software may be used and distributed in accordance with
# the terms of the DINOv3 License Agreement.

import math

import torch
from torch import nn
from torch.nn.init import trunc_normal_


class CAMHead(nn.Module):
    """Projection MLP outputting L2-normalized embeddings for non-parametric CAM banks.

    Prototype weights live in the external Complexity-Adaptive Memory banks rather than
    a learnable linear classification layer, avoiding 67M unused last_layer parameters.
    Optionally includes a single learnable cosine logit scale (stored as a 1-D vector of
    length `bottleneck_dim` named `logit_scale_gamma` for clean FSDP2 sharding and zero
    weight decay) to match the radial norm adaptivity of parametric heads without storing
    prototype matrices.
    """

    def __init__(
        self,
        in_dim,
        out_dim=None,
        use_bn=False,
        nlayers=3,
        hidden_dim=2048,
        bottleneck_dim=256,
        mlp_bias=True,
        learnable_logit_scale: bool = False,
        logit_scale_init: float = 1.0,
        logit_scale_min: float = 0.5,
        logit_scale_max: float = 2.5,
    ):
        super().__init__()
        del out_dim  # Retained for config/call-site compatibility; prototypes live in Memory.
        nlayers = max(nlayers, 1)
        self.bottleneck_dim = int(bottleneck_dim)
        self.learnable_logit_scale = bool(learnable_logit_scale)
        self.logit_scale_init = float(logit_scale_init)
        self.logit_scale_min = float(logit_scale_min)
        self.logit_scale_max = float(logit_scale_max)
        self.mlp = _build_mlp(
            nlayers,
            in_dim,
            bottleneck_dim,
            hidden_dim=hidden_dim,
            use_bn=use_bn,
            bias=mlp_bias,
        )
        if self.learnable_logit_scale:
            self.logit_scale_gamma = nn.Parameter(
                torch.full((self.bottleneck_dim,), math.log(max(self.logit_scale_init, 1e-4)))
            )
        else:
            self.logit_scale_gamma = None

    def init_weights(self) -> None:
        self.apply(self._init_weights)
        if self.logit_scale_gamma is not None:
            with torch.no_grad():
                self.logit_scale_gamma.fill_(math.log(max(self.logit_scale_init, 1e-4)))

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)

    def _compute_logit_scale(self, ref_tensor: torch.Tensor) -> torch.Tensor:
        if self.logit_scale_gamma is None:
            return ref_tensor.new_tensor(1.0, dtype=torch.float32)
        return self.logit_scale_gamma.float().mean().exp().clamp(self.logit_scale_min, self.logit_scale_max)

    def forward(self, x, no_last_layer=False, only_last_layer=False, return_logit_scale: bool = False):
        del no_last_layer, only_last_layer
        x = self.mlp(x)
        eps = 1e-6 if x.dtype == torch.float16 else 1e-12
        x = nn.functional.normalize(x, dim=-1, p=2, eps=eps)
        if return_logit_scale:
            return x, self._compute_logit_scale(x)
        return x


class ParametricDINOHead(CAMHead):
    """Standard DINOv3 parametric projection head with learnable linear prototype weights.

    Subclasses `CAMHead` to reuse the exact projection MLP and L2-normalization while
    keeping `CAMHead` itself free of dead prototype parameters.
    """

    def __init__(
        self,
        in_dim,
        out_dim,
        use_bn=False,
        nlayers=3,
        hidden_dim=2048,
        bottleneck_dim=256,
        mlp_bias=True,
        learnable_logit_scale: bool = False,
        logit_scale_init: float = 1.0,
        logit_scale_min: float = 0.5,
        logit_scale_max: float = 2.5,
    ):
        del learnable_logit_scale, logit_scale_init, logit_scale_min, logit_scale_max
        super().__init__(
            in_dim=in_dim,
            out_dim=out_dim,
            use_bn=use_bn,
            nlayers=nlayers,
            hidden_dim=hidden_dim,
            bottleneck_dim=bottleneck_dim,
            mlp_bias=mlp_bias,
            learnable_logit_scale=False,
        )
        self.last_layer = nn.Linear(bottleneck_dim, out_dim, bias=False)

    def forward(self, x, no_last_layer=False, only_last_layer=False, return_logit_scale: bool = False):
        del only_last_layer
        x = super().forward(x)
        if not no_last_layer:
            x = self.last_layer(x)
        if return_logit_scale:
            return x, x.new_tensor(1.0, dtype=torch.float32)
        return x


def _build_mlp(nlayers, in_dim, bottleneck_dim, hidden_dim=None, use_bn=False, bias=True):
    if nlayers == 1:
        return nn.Linear(in_dim, bottleneck_dim, bias=bias)
    layers = [nn.Linear(in_dim, hidden_dim, bias=bias)]
    if use_bn:
        layers.append(nn.BatchNorm1d(hidden_dim))
    layers.append(nn.GELU())
    for _ in range(nlayers - 2):
        layers.append(nn.Linear(hidden_dim, hidden_dim, bias=bias))
        if use_bn:
            layers.append(nn.BatchNorm1d(hidden_dim))
        layers.append(nn.GELU())
    layers.append(nn.Linear(hidden_dim, bottleneck_dim, bias=bias))
    return nn.Sequential(*layers)
