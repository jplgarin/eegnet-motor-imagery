"""Band-pass filtering and per-trial standardization.

Both steps are stateless with respect to the dataset: band-pass uses fixed
cutoffs and per-trial standardization uses only statistics from within each
trial. Neither learns parameters across trials, so applying them up front cannot
leak information between the train and test sides of a LOSO fold.
"""

from __future__ import annotations

import mne
import numpy as np
from numpy.typing import NDArray


def bandpass(
    data: NDArray[np.float64], sfreq: float, l_freq: float, h_freq: float
) -> NDArray[np.float64]:
    """Zero-phase FIR band-pass on a (n_channels, n_times) array.

    Delegates to MNE so the FIR design and zero-phase application match standard
    EEG practice; the same band is applied before both EEGNet and CSP+LDA.
    """
    filtered = mne.filter.filter_data(
        data.astype(np.float64), sfreq, l_freq, h_freq, verbose="ERROR"
    )
    return np.asarray(filtered, dtype=np.float64)


def standardize_per_trial(x: NDArray[np.float32]) -> NDArray[np.float32]:
    """Channel-wise z-score within each trial of a (n_trials, n_channels, n_times) batch.

    Statistics come only from the trial being normalized, so this is safe to apply
    before fold splitting. EEGNet trains on these; CSP keeps the raw band-passed
    trials because it has its own covariance-based normalization.
    """
    mean = x.mean(axis=2, keepdims=True)
    std = x.std(axis=2, keepdims=True)
    result: NDArray[np.float32] = ((x - mean) / (std + 1e-7)).astype(np.float32)
    return result
