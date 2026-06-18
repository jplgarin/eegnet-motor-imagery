"""The ``TrialSet`` contract that decouples the dataset from everything downstream.

Models, the baseline, and the LOSO harness only ever see a ``TrialSet``. Swapping
eegbci for another corpus (for example a clinical recording set) means writing a
new builder that emits this same structure; no model or validation code changes.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from ..config import ExperimentConfig
from .eegbci import load_subject
from .subjects import included_subjects


@dataclass(frozen=True)
class TrialSet:
    """Trials, labels, and the subject each trial belongs to.

    ``x``: (n_trials, n_channels, n_times) float32.
    ``y``: (n_trials,) int64 in {0, 1}.
    ``groups``: (n_trials,) int64 subject id, the leave-one-subject-out key.
    """

    x: NDArray[np.float32]
    y: NDArray[np.int64]
    groups: NDArray[np.int64]

    def __post_init__(self) -> None:
        if not (self.x.shape[0] == self.y.shape[0] == self.groups.shape[0]):
            raise ValueError(
                f"Length mismatch: x={self.x.shape[0]}, y={self.y.shape[0]}, "
                f"groups={self.groups.shape[0]}"
            )
        if self.x.ndim != 3:
            raise ValueError(f"x must be 3D (trials, channels, times), got {self.x.shape}")

    @property
    def n_trials(self) -> int:
        return int(self.x.shape[0])

    @property
    def n_channels(self) -> int:
        return int(self.x.shape[1])

    @property
    def n_times(self) -> int:
        return int(self.x.shape[2])

    @property
    def subjects(self) -> list[int]:
        return [int(s) for s in np.unique(self.groups)]


def build_trialset(
    cfg: ExperimentConfig,
    subjects: list[int] | None = None,
    progress: Callable[[int, int, int], None] | None = None,
) -> TrialSet:
    """Build a ``TrialSet`` by loading each subject and tagging trials by subject.

    ``subjects`` defaults to the fixed included cohort. ``progress`` is called as
    ``(subject, index, total)`` after each subject loads, for the reproduction
    script to report progress without this module knowing about logging.
    """
    subject_list = included_subjects() if subjects is None else subjects
    xs: list[NDArray[np.float32]] = []
    ys: list[NDArray[np.int64]] = []
    gs: list[NDArray[np.int64]] = []
    total = len(subject_list)
    for i, subject in enumerate(subject_list):
        x, y = load_subject(subject, cfg)
        xs.append(x)
        ys.append(y)
        gs.append(np.full(x.shape[0], subject, dtype=np.int64))
        if progress is not None:
            progress(subject, i + 1, total)
    return TrialSet(
        x=np.concatenate(xs, axis=0),
        y=np.concatenate(ys, axis=0),
        groups=np.concatenate(gs, axis=0),
    )
