"""Cut continuous signal into fixed-length trials around event onsets.

Epoching lives in this repo, not tidyeeg: tidyeeg standardizes the continuous
recording, and the choice of window relative to a cue is a task decision that
belongs to the benchmark.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray


def epoch_trials(
    signal: NDArray[np.float64],
    sfreq: float,
    onsets_seconds: NDArray[np.float64],
    tmin: float,
    tmax: float,
) -> tuple[NDArray[np.float64], NDArray[np.intp]]:
    """Extract (n_kept, n_channels, n_samples) trials and the kept event indices.

    Each trial spans ``[onset + tmin, onset + tmax)`` so every trial has exactly
    ``round((tmax - tmin) * sfreq)`` samples. Events whose window would fall
    outside the recording are skipped; the returned index array reports which
    events survived so callers can keep their labels aligned.
    """
    n_channels, n_times = signal.shape
    width = round((tmax - tmin) * sfreq)
    if width <= 0:
        raise ValueError(f"Empty epoch window: tmax ({tmax}) must exceed tmin ({tmin})")

    trials: list[NDArray[np.float64]] = []
    kept: list[int] = []
    for i, onset in enumerate(onsets_seconds):
        start = round((float(onset) + tmin) * sfreq)
        stop = start + width
        if start < 0 or stop > n_times:
            continue
        trials.append(signal[:, start:stop])
        kept.append(i)

    if not trials:
        return np.empty((0, n_channels, width), dtype=signal.dtype), np.empty(0, dtype=np.intp)
    return np.stack(trials, axis=0), np.asarray(kept, dtype=np.intp)
