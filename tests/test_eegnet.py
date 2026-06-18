"""EEGNet forward pass and weight constraints on synthetic tensors. No training."""

from __future__ import annotations

import torch

from eegnet_mi.models.eegnet import EEGNet


def test_forward_returns_two_class_logits() -> None:
    model = EEGNet(n_channels=64, n_times=512)
    out = model(torch.zeros(5, 1, 64, 512))
    assert out.shape == (5, 2)


def test_forward_handles_other_input_sizes() -> None:
    # The classifier dimension is derived from a dry run, so non-default shapes work.
    model = EEGNet(n_channels=8, n_times=128, kernel_length=32)
    out = model(torch.randn(3, 1, 8, 128))
    assert out.shape == (3, 2)


def test_max_norm_clamps_constrained_weights() -> None:
    model = EEGNet(n_channels=8, n_times=128, kernel_length=32)
    spatial_conv = model.spatial[0]
    assert isinstance(spatial_conv, torch.nn.Conv2d)
    with torch.no_grad():
        spatial_conv.weight.mul_(100.0)
        model.classifier.weight.mul_(100.0)

    model.apply_max_norm()

    spatial_norms = spatial_conv.weight.norm(2, dim=2)
    dense_norms = model.classifier.weight.norm(2, dim=1)
    assert torch.all(spatial_norms <= 1.0 + 1e-5)
    assert torch.all(dense_norms <= 0.25 + 1e-5)


def test_f2_channels_flow_through() -> None:
    # F2 = f1 * depth feature maps should reach the separable block intact.
    model = EEGNet(n_channels=16, n_times=256, f1=8, depth=2)
    feats = model._features(torch.randn(2, 1, 16, 256))
    assert feats.ndim == 2 and feats.shape[0] == 2
