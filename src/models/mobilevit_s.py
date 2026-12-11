"""MobileViT-S adapter for the shared train-from-scratch benchmark pipeline."""

from __future__ import annotations

import torch
import torch.nn as nn


class MobileViTS(nn.Module):
    """Keep timm's native MobileViT-S architecture and expose the benchmark API.

    Weights are always initialized from scratch. Image preprocessing remains the
    responsibility of the shared dataset pipeline, just as for the other models.
    """

    def __init__(
        self,
        num_classes: int = 6,
        width_mult: float = 1.0,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        if width_mult != 1.0:
            raise ValueError(
                "MobileViT-S uses its native width and depth; width_mult must be 1.0."
            )

        # Keep timm optional for users running only the original MobileNet models.
        try:
            import timm
        except ModuleNotFoundError as exc:
            if exc.name != "timm":
                raise
            raise ImportError(
                "MobileViT-S requires timm. Install its dependencies with "
                "`python -m pip install -r requirements-mobilevit.txt`."
            ) from exc

        self.model = timm.create_model(
            "mobilevit_s",
            pretrained=False,
            num_classes=num_classes,
            drop_rate=dropout,
        )
        self.num_features = self.model.num_features

        # Full backward hooks used by Grad-CAM must not see in-place activations.
        for module in self.model.modules():
            if isinstance(module, (nn.ReLU, nn.ReLU6, nn.SiLU, nn.Hardswish, nn.Hardsigmoid)):
                module.inplace = False

    @property
    def conv_head(self) -> nn.Module:
        """Expose the final spatial feature layer without registering it twice."""
        return self.model.final_conv

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        """Return native 640-D pooled embeddings before dropout and classification."""
        features = self.model.forward_features(x)
        return torch.flatten(self.model.head.global_pool(features), 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return unnormalized class logits using the native MobileViT-S head."""
        return self.model(x)
