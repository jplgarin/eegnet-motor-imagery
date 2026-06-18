"""Epoching shape, alignment, and out-of-bounds handling."""

from __future__ import annotations

import numpy as np

from eegnet_mi.data.epoching import epoch_trials


def test_window_length_and_count() -> None:
    sfreq = 128.0
    signal = np.zeros((8, 128 * 10))
    onsets = np.array([1.0, 2.0, 3.0])
    x, kept = epoch_trials(signal, sfreq, onsets, tmin=0.0, tmax=4.0)
    assert x.shape == (3, 8, 512)
    assert np.array_equal(kept, [0, 1, 2])


def test_out_of_bounds_events_dropped_with_index() -> None:
    sfreq = 128.0
    signal = np.zeros((4, 128 * 7))  # 7 seconds
    # Windows: [0,4) and [2,6) fit; [4.5, 8.5) overruns the 7 s recording.
    onsets = np.array([0.0, 2.0, 4.5])
    x, kept = epoch_trials(signal, sfreq, onsets, tmin=0.0, tmax=4.0)
    assert x.shape[0] == 2
    assert np.array_equal(kept, [0, 1])


def test_content_alignment() -> None:
    sfreq = 100.0
    signal = np.tile(np.arange(1000, dtype=np.float64), (2, 1))
    x, _ = epoch_trials(signal, sfreq, np.array([1.0]), tmin=0.0, tmax=1.0)
    # Window starts at sample round(1.0 * 100) = 100.
    assert x[0, 0, 0] == 100.0
    assert x[0, 0, -1] == 199.0
