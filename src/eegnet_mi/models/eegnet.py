"""EEGNet (Lawhern et al., 2018), written from scratch for binary classification.

The architecture is a compact CNN tailored to EEG. Block 1 learns temporal
band-pass-like filters (a wide temporal conv) and then spatial filters per
temporal filter (a depthwise conv across the channel axis). Block 2 is a
separable conv that mixes the learned feature maps cheaply. The two max-norm
weight constraints from the original work are reproduced, since they matter for
its regularization behaviour and are not a PyTorch built-in.

Input shape is (batch, 1, n_channels, n_times); the singleton dimension is the
image "colour" channel the 2D convs operate on.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn


def _max_norm_(weight: Tensor, max_value: float, dim: int) -> None:
    """Rescale slices of ``weight`` in place so their L2 norm never exceeds ``max_value``.

    This reproduces Keras' ``max_norm`` kernel constraint, which EEGNet applies to
    the depthwise spatial filters and the dense layer. PyTorch has no equivalent,
    so it is enforced after each optimizer step (see the trainer).
    """
    with torch.no_grad():
        norm = weight.norm(2, dim=dim, keepdim=True).clamp_min(1e-8)
        desired = norm.clamp(max=max_value)
        weight.mul_(desired / norm)


class EEGNet(nn.Module):
    """Binary EEGNet. ``forward`` returns 2-class logits."""

    def __init__(
        self,
        n_channels: int,
        n_times: int,
        f1: int = 8,
        depth: int = 2,
        kernel_length: int = 64,
        dropout: float = 0.25,
        n_classes: int = 2,
    ) -> None:
        super().__init__()
        f2 = f1 * depth
        self.depthwise_max_norm = 1.0
        self.dense_max_norm = 0.25

        # Block 1: temporal conv (same-length via padding) then per-filter spatial conv.
        self.temporal = nn.Sequential(
            nn.Conv2d(1, f1, (1, kernel_length), padding=(0, kernel_length // 2), bias=False),
            nn.BatchNorm2d(f1),
        )
        self.spatial = nn.Sequential(
            nn.Conv2d(f1, f2, (n_channels, 1), groups=f1, bias=False),
            nn.BatchNorm2d(f2),
            nn.ELU(),
            nn.AvgPool2d((1, 4)),
            nn.Dropout(dropout),
        )
        # Block 2: separable conv (depthwise temporal then pointwise mixing).
        self.separable = nn.Sequential(
            nn.Conv2d(f2, f2, (1, 16), padding=(0, 8), groups=f2, bias=False),
            nn.Conv2d(f2, f2, (1, 1), bias=False),
            nn.BatchNorm2d(f2),
            nn.ELU(),
            nn.AvgPool2d((1, 8)),
            nn.Dropout(dropout),
        )

        # Derive the flattened feature size from a dry run so padding/pooling edge
        # effects are accounted for exactly rather than by a hand-computed formula.
        with torch.no_grad():
            dummy = torch.zeros(1, 1, n_channels, n_times)
            n_features = self._features(dummy).shape[1]
        self.classifier = nn.Linear(n_features, n_classes)

    def _features(self, x: Tensor) -> Tensor:
        x = self.temporal(x)
        x = self.spatial(x)
        x = self.separable(x)
        return torch.flatten(x, start_dim=1)

    def forward(self, x: Tensor) -> Tensor:
        logits: Tensor = self.classifier(self._features(x))
        return logits

    def apply_max_norm(self) -> None:
        """Clamp the constrained weights. Call after each optimizer step."""
        spatial_conv = self.spatial[0]
        assert isinstance(spatial_conv, nn.Conv2d)
        _max_norm_(spatial_conv.weight, self.depthwise_max_norm, dim=2)
        _max_norm_(self.classifier.weight, self.dense_max_norm, dim=1)
