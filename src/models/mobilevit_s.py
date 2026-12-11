"""MobileViT-S with the feature and Grad-CAM interfaces used by this project."""

from __future__ import annotations

import torch
from torch import nn


class MobileViTS(nn.Module):
    """Train the timm MobileViT-S architecture from scratch on six defect classes."""

    def __init__(self, num_classes: int = 6, dropout: float = 0.2) -> None:
        super().__init__()
        import timm

        self.backbone = timm.create_model(
            "mobilevit_s", pretrained=False, num_classes=num_classes, drop_rate=dropout
        )

    @property
    def conv_head(self) -> nn.Module:
        """Expose the final spatial convolution for the existing Grad-CAM helper."""
        return self.backbone.final_conv

    def extract_features(self, images: torch.Tensor) -> torch.Tensor:
        """Return pooled 640-dimensional embeddings before classification."""
        features = self.backbone.forward_features(images)
        return self.backbone.forward_head(features, pre_logits=True)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.backbone(images)
