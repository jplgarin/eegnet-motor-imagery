"""Deterministic seeding so a reported number can be reproduced bit for bit."""

from __future__ import annotations

import os
import random

import numpy as np
import torch


def set_seed(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch and force deterministic CPU kernels."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    # Deterministic algorithms make CPU runs reproducible across machines; the
    # benchmark is CPU-first so this carries no meaningful performance cost.
    torch.use_deterministic_algorithms(True)
