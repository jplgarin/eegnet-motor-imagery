"""Band-pass and per-trial standardization on synthetic signals."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from eegnet_mi.data.preprocess import bandpass, standardize_per_trial


def test_bandpass_preserves_shape(signal: NDArray[np.float64]) -> None:
    out = bandpass(signal, sfreq=128.0, l_freq=4.0, h_freq=40.0)
    assert out.shape == signal.shape


def test_bandpass_attenuates_out_of_band_tone() -> None:
    sfreq = 128.0
    t = np.arange(2048) / sfreq
    # A 60 Hz tone sits above the 40 Hz high edge and should be strongly reduced.
    tone = np.sin(2 * np.pi * 60 * t)[None, :]
    out = bandpass(tone, sfreq, 4.0, 40.0)
    assert out.std() < 0.2 * tone.std()


def test_per_trial_standardization_is_zero_mean_unit_std() -> None:
    rng = np.random.default_rng(2)
    x = (rng.standard_normal((5, 8, 256)) * 3 + 7).astype(np.float32)
    out = standardize_per_trial(x)
    assert np.allclose(out.mean(axis=2), 0.0, atol=1e-5)
    assert np.allclose(out.std(axis=2), 1.0, atol=1e-3)
