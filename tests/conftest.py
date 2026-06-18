"""Shared synthetic fixtures. Nothing here touches the network or trains a model."""

from __future__ import annotations

import numpy as np
import pytest
from numpy.typing import NDArray

from eegnet_mi.data.dataset import TrialSet


def make_trialset(
    n_subjects: int = 5, trials_per_subject: int = 12, n_channels: int = 8, n_times: int = 128
) -> TrialSet:
    """Build a small labelled TrialSet with a recoverable class signal.

    Class 1 gets a slightly stronger sinusoid on the first channel so CSP/LDA and
    any real classifier can do better than chance, without needing real data.
    """
    rng = np.random.default_rng(0)
    xs, ys, gs = [], [], []
    t = np.arange(n_times)
    for subject in range(1, n_subjects + 1):
        x = rng.standard_normal((trials_per_subject, n_channels, n_times)).astype(np.float32)
        y = rng.integers(0, 2, trials_per_subject).astype(np.int64)
        x[y == 1, 0, :] += 0.8 * np.sin(2 * np.pi * 10 * t / n_times).astype(np.float32)
        xs.append(x)
        ys.append(y)
        gs.append(np.full(trials_per_subject, subject, dtype=np.int64))
    return TrialSet(
        x=np.concatenate(xs), y=np.concatenate(ys), groups=np.concatenate(gs)
    )


@pytest.fixture
def trialset() -> TrialSet:
    return make_trialset()


@pytest.fixture
def signal() -> NDArray[np.float64]:
    rng = np.random.default_rng(1)
    return rng.standard_normal((8, 1024)).astype(np.float64)
