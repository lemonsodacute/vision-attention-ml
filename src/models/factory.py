"""Unified model factory for MobileNetV2 variants and MobileViT-S."""

from __future__ import annotations

import torch.nn as nn

from src.models.ca_ms_mobilenet_v2 import CAMSMobileNetV2
from src.models.mobilevit_s_variants import VARIANTS


SUPPORTED_MODELS = ("mobilenetv2", "cbam_mobilenetv2", "ca_ms_mobilenetv2", *VARIANTS.values())


def build_model(
    model_name: str,
    num_classes: int = 6,
    width_mult: float = 1.0,
    dropout: float = 0.2,
    ca_stages: tuple[int, ...] | list[int] = (4, 5, 6),
    use_multiscale: bool = True,
    use_ca: bool = True,
) -> nn.Module:
    """Instantiate a supported architecture with train-from-scratch initialization."""
    if not isinstance(model_name, str) or not model_name.strip():
        raise ValueError(
            f"Unknown model_name {model_name!r}. Supported models: {SUPPORTED_MODELS}."
        )

    key = model_name.strip().lower()
    if key == "mobilevit_s":
        from src.models.mobilevit_s import MobileViTS

        return MobileViTS(num_classes=num_classes, dropout=dropout)

    if key in VARIANTS.values():
        from src.models.mobilevit_s_variants import MobileViTSVariant

        return MobileViTSVariant(key, num_classes=num_classes, dropout=dropout)

    if key == "mobilenetv2":
        from src.models.mobilenet_v2_base import MobileNetV2Base

        return MobileNetV2Base(
            num_classes=num_classes,
            width_mult=width_mult,
            dropout=dropout,
        )

    if key == "cbam_mobilenetv2":
        from src.models.cbam_mobilenet_v2 import CBAMMobileNetV2

        return CBAMMobileNetV2(
            num_classes=num_classes,
            width_mult=width_mult,
            dropout=dropout,
        )

    if key == "ca_ms_mobilenetv2":
        return CAMSMobileNetV2(
            num_classes=num_classes,
            width_mult=width_mult,
            dropout=dropout,
            ca_stages=tuple(ca_stages),
            use_multiscale=use_multiscale,
            use_ca=use_ca,
        )

    raise ValueError(
        f"Unknown model_name {model_name!r}. Supported models: {SUPPORTED_MODELS}."
    )
