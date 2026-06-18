"""Training utilities: deterministic seeding and the EEGNet fold estimator."""

from __future__ import annotations

from .seed import set_seed
from .trainer import EEGNetClassifier

__all__ = ["EEGNetClassifier", "set_seed"]
