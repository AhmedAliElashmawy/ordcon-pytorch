"""
OrdCon Backbone & Projection Heads:
  - Feature extractor: scratch torchvision.models.resnet50(weights=None)
  - Contrastive head(s): 2048-D fully connected layer for Age (and parallel
    2048-D Identity head + GRL on Age branch when multitask=True for AIFR)
  - Stage-2 Age Estimation head: additional Linear(2048, 1) trained with L1 loss
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models as tv_models

from .grl import GradientReversalLayer


class OrdConEncoder(nn.Module):
    """
    Scratch ResNet-50 encoder with 2048-D FC projection head(s).
    Strictly uses weights=None (no ImageNet, ArcFace, or IMDB-WIKI pretraining).
    """

    def __init__(self, feat_dim: int = 2048, multitask: bool = False):
        super().__init__()
        self.feat_dim = feat_dim
        self.multitask = multitask

        backbone = tv_models.resnet50(weights=None)
        in_features = backbone.fc.in_features  # 2048
        backbone.fc = nn.Identity()
        self.backbone = backbone

        self.age_head = nn.Linear(in_features, feat_dim)

        if multitask:
            self.grl = GradientReversalLayer(scale=1.0)
            self.id_head = nn.Linear(in_features, feat_dim)
        else:
            self.grl = None
            self.id_head = None

    def set_grl_scale(self, scale: float) -> None:
        if self.grl is not None:
            self.grl.set_scale(scale)

    def forward(self, x: torch.Tensor):
        """
        Returns:
            - If multitask=False (AE): z_age tensor of shape [B, feat_dim].
            - If multitask=True (AIFR): (z_age, z_id) tuple, each [B, feat_dim].
        """
        h = self.backbone(x)
        if not self.multitask:
            return self.age_head(h)

        z_age = self.age_head(self.grl(h))
        z_id = self.id_head(h)
        return z_age, z_id


class OrdConAgeEstimator(nn.Module):
    """
    Stage-2 Age Estimation model:
    Adds a Linear(2048, 1) layer on top of the pretrained OrdCon age feature z_age.
    """

    def __init__(
        self,
        encoder: OrdConEncoder,
        freeze_encoder: bool = False,
        normalize_features: bool = True,
        init_bias: float | None = None,
    ):
        super().__init__()
        self.encoder = encoder
        self.freeze_encoder = freeze_encoder
        self.normalize_features = normalize_features
        self.regressor = nn.Linear(encoder.feat_dim, 1)

        if init_bias is not None:
            nn.init.constant_(self.regressor.bias, float(init_bias))

        if freeze_encoder:
            for p in self.encoder.parameters():
                p.requires_grad = False

    def train(self, mode: bool = True):
        super().train(mode)
        if self.freeze_encoder:
            # Keep frozen encoder BN stats fixed during linear probing
            self.encoder.eval()
        return self

    def forward(
        self, x: torch.Tensor, return_features: bool = False
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        if self.freeze_encoder:
            with torch.no_grad():
                out = self.encoder(x)
        else:
            out = self.encoder(x)

        z_age = out[0] if isinstance(out, tuple) else out
        if self.normalize_features:
            z_age = F.normalize(z_age, dim=-1, eps=1e-8)
        pred_age = self.regressor(z_age).squeeze(-1)

        if return_features:
            return pred_age, z_age
        return pred_age
