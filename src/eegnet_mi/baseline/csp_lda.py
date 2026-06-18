"""CSP + LDA, the standard classical pipeline for binary motor imagery.

Common Spatial Patterns learns spatial filters that maximize the variance ratio
between the two classes; LDA then classifies the log-variance of the filtered
signals. It is the natural point of reference for a deep model on this task, and
it runs under the identical LOSO protocol so the comparison is honest. Both CSP
and LDA are fit only on each fold's training subjects.

CSP comes from MNE rather than being reimplemented: unlike EEGNet, it is not the
subject of this repo, and a battle-tested implementation keeps the baseline
trustworthy.
"""

from __future__ import annotations

import numpy as np
from mne.decoding import CSP
from numpy.typing import NDArray
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.pipeline import Pipeline


class _CSPLDA:
    """Thin fit/predict adapter so the baseline matches the EEGNet estimator API.

    CSP expects float64 (n_trials, n_channels, n_times); the rest of the pipeline
    is plain scikit-learn. Wrapping it keeps the LOSO harness model-agnostic.
    """

    def __init__(self, n_components: int) -> None:
        self.pipeline: Pipeline = Pipeline(
            [
                ("csp", CSP(n_components=n_components, reg=None, log=True, norm_trace=False)),
                ("lda", LinearDiscriminantAnalysis()),
            ]
        )

    def fit(self, x: NDArray[np.float32], y: NDArray[np.int64]) -> _CSPLDA:
        self.pipeline.fit(x.astype(np.float64), y)
        return self

    def predict(self, x: NDArray[np.float32]) -> NDArray[np.int64]:
        preds = self.pipeline.predict(x.astype(np.float64))
        return np.asarray(preds, dtype=np.int64)


def make_csp_lda(n_components: int = 6) -> _CSPLDA:
    """Build a fresh CSP+LDA estimator for one fold."""
    return _CSPLDA(n_components=n_components)
