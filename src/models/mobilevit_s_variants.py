"""Ablate channel attention and multi-scale spatial filtering after MobileViT fusion."""

from __future__ import annotations

import torch
from torch import nn

from .mobilevit_s import MobileViTS


VARIANTS = {
    "v1": "mobilevit_s",
    "v2": "mobilevit_s_se",
    "v3": "mobilevit_s_ms",
    "v4": "mobilevit_s_ms_se",
}


class SqueezeExcitation(nn.Module):
    """Reweight the fused local/global channels for each image, reduction ratio 8."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        hidden = channels // 8
        self.gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, hidden, 1),
            nn.ReLU(),
            nn.Conv2d(hidden, channels, 1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.gate(x)


class MultiScaleResidual(nn.Module):
    """Retain the input and add a correction from two depthwise receptive fields."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.local = nn.Conv2d(channels, channels, 3, padding=1, groups=channels, bias=False)
        self.wide = nn.Conv2d(channels, channels, 5, padding=2, groups=channels, bias=False)
        self.project = nn.Sequential(
            nn.BatchNorm2d(channels), nn.SiLU(),
            nn.Conv2d(channels, channels, 1, bias=False), nn.BatchNorm2d(channels),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.project(self.local(x) + self.wide(x))


class MobileViTSVariant(MobileViTS):
    """Same timm backbone, head and Grad-CAM interface as the archived baseline."""

    def __init__(self, model_name: str, num_classes: int = 6, dropout: float = 0.2) -> None:
        if model_name not in (VARIANTS["v2"], VARIANTS["v3"], VARIANTS["v4"]):
            raise ValueError(f"Unknown MobileViT-S variant: {model_name}")
        super().__init__(num_classes=num_classes, dropout=dropout)
        stages = self.backbone.stages
        # Initialize shared components in the same order for each paired seed.
        # Preserve the post-backbone RNG state for the rest of the experiment.
        channels = (96, 128, 160)
        with torch.random.fork_rng(devices=[]):
            ms = [MultiScaleResidual(c) for c in channels]
            se = [SqueezeExcitation(c) for c in channels]
        for i, c in enumerate(channels):
            stage = stages[i + 2]
            fusion = getattr(stage[-1], "conv_fusion", None)
            if getattr(getattr(fusion, "conv", None), "out_channels", None) != c:
                raise RuntimeError("Unexpected MobileViT-S fusion layout. Use timm==1.0.32.")
            if model_name in (VARIANTS["v3"], VARIANTS["v4"]):
                stage.add_module("ms", ms[i])
            if model_name in (VARIANTS["v2"], VARIANTS["v4"]):
                stage.add_module("se", se[i])
