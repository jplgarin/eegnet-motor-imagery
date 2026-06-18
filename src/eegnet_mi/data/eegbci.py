"""Load eegbci imagined-fist trials: tidyeeg standardizes the signal, MNE supplies events.

tidyeeg v0.1 owns loading and standardization (montage, average reference,
resample). Its :class:`~tidyeeg.TidyEEG` container deliberately keeps only the
signal, so it does not carry the T0/T1/T2 annotations this task needs. Rather
than modify tidyeeg, the event timing is read here straight from the EDF via
MNE, kept in seconds, and converted to samples at the resampled rate. Band-pass
and epoching also live here, as planned: tidyeeg standardizes, this repo turns
the continuous signal into labelled trials.

Label mapping for runs 4, 8, 12 (imagined fists), per the PhysioNet eegbci task
definition: annotation T1 marks left-fist imagery, T2 marks right-fist imagery,
T0 marks rest and is dropped. The mapping is asserted, not assumed.
"""

from __future__ import annotations

import warnings

import mne
import numpy as np
import tidyeeg
from mne.datasets import eegbci
from numpy.typing import NDArray

from ..config import ExperimentConfig
from .epoching import epoch_trials
from .preprocess import bandpass
from .subjects import EXPECTED_SFREQ

# Annotation description -> class label. Left fist = 0, right fist = 1.
LABEL_MAP: dict[str, int] = {"T1": 0, "T2": 1}


class InconsistentRecordingError(RuntimeError):
    """Raised when a recording does not match the cohort's expected sampling rate."""


def _run_paths(subject: int, runs: tuple[int, ...]) -> list[str]:
    paths = eegbci.load_data(subject, list(runs), update_path=True, verbose="ERROR")
    return [str(p) for p in paths]


def _events_seconds(path: str) -> tuple[NDArray[np.float64], NDArray[np.int64]]:
    """Return (onset_seconds, labels) for the T1/T2 events of one run.

    Onsets are referenced to the start of the data array (first_samp removed) and
    expressed in seconds, so they stay valid after tidyeeg resamples the signal.
    """
    raw = mne.io.read_raw_edf(path, preload=False, verbose="ERROR")
    sfreq = float(raw.info["sfreq"])
    if not np.isclose(sfreq, EXPECTED_SFREQ):
        raise InconsistentRecordingError(
            f"{path}: sampling rate {sfreq} Hz, expected {EXPECTED_SFREQ} Hz"
        )

    events, event_id = mne.events_from_annotations(raw, verbose="ERROR")
    for desc in LABEL_MAP:
        if desc not in event_id:
            raise ValueError(f"{path}: expected annotation {desc!r}, found {sorted(event_id)}")

    code_to_label = {event_id[desc]: label for desc, label in LABEL_MAP.items()}
    keep = np.array([code in code_to_label for code in events[:, 2]], dtype=bool)
    onsets = (events[keep, 0] - raw.first_samp).astype(np.float64) / sfreq
    labels = np.array([code_to_label[c] for c in events[keep, 2]], dtype=np.int64)
    return onsets, labels


def _standardized_signal(path: str, cfg: ExperimentConfig) -> NDArray[np.float64]:
    """Load and standardize one run's continuous signal via tidyeeg, then band-pass."""
    eeg = tidyeeg.load_edf(path)
    with warnings.catch_warnings():
        # Sensor positions are unused downstream (EEGNet and CSP read the array, not
        # the montage), so a montage-name mismatch warning is not actionable here.
        warnings.simplefilter("ignore")
        eeg = tidyeeg.standardize(
            eeg,
            montage=cfg.preprocess.montage,
            reference=cfg.preprocess.reference,
            sfreq=cfg.preprocess.sfreq,
        )
    pp = cfg.preprocess
    return bandpass(eeg.to_numpy(), pp.sfreq, pp.l_freq, pp.h_freq)


def load_subject(
    subject: int, cfg: ExperimentConfig
) -> tuple[NDArray[np.float32], NDArray[np.int64]]:
    """Return (X, y) for one subject across all configured runs.

    X has shape (n_trials, n_channels, n_times) as float32; y is 0/1.
    """
    xs: list[NDArray[np.float32]] = []
    ys: list[NDArray[np.int64]] = []
    for path in _run_paths(subject, cfg.runs):
        onsets, labels = _events_seconds(path)
        signal = _standardized_signal(path, cfg)
        x_run, kept = epoch_trials(
            signal, cfg.preprocess.sfreq, onsets, cfg.epoch.tmin, cfg.epoch.tmax
        )
        # The epocher drops any event whose window runs past the recording end;
        # index the labels by the survivors so X and y stay aligned exactly.
        xs.append(x_run.astype(np.float32))
        ys.append(labels[kept])
    return np.concatenate(xs, axis=0), np.concatenate(ys, axis=0)
