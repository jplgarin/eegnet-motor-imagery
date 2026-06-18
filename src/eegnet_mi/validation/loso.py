"""The leave-one-subject-out harness, where leakage is prevented structurally.

A fold holds out one subject entirely: every trial from that subject is in the
test set and none are in the training set. The harness asserts this disjointness
on every fold, and each estimator is rebuilt and refit per fold, so anything an
estimator learns (CSP filters, LDA, EEGNet weights) sees only the training
subjects. This is the whole point of the benchmark, so it is enforced in code
rather than left to convention.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from typing import Protocol

import numpy as np
from numpy.typing import NDArray

from ..data.dataset import TrialSet
from .metrics import FoldResult, accuracy


class Estimator(Protocol):
    """Minimal fit/predict surface shared by EEGNet and the CSP+LDA baseline."""

    def fit(self, x: NDArray[np.float32], y: NDArray[np.int64]) -> Estimator: ...

    def predict(self, x: NDArray[np.float32]) -> NDArray[np.int64]: ...


def iter_loso_folds(
    groups: NDArray[np.int64],
) -> Iterator[tuple[int, NDArray[np.intp], NDArray[np.intp]]]:
    """Yield ``(held_out_subject, train_idx, test_idx)`` for each subject.

    Subjects are iterated in ascending id so fold order is deterministic.
    """
    for subject in [int(s) for s in np.unique(groups)]:
        test_idx = np.flatnonzero(groups == subject)
        train_idx = np.flatnonzero(groups != subject)
        yield subject, train_idx, test_idx


def run_loso(
    data: TrialSet,
    estimator_factory: Callable[[], Estimator],
    on_fold: Callable[[FoldResult], None] | None = None,
    skip_subjects: set[int] | None = None,
) -> list[FoldResult]:
    """Run LOSO and return one :class:`FoldResult` per held-out subject.

    ``estimator_factory`` must return a fresh, unfitted estimator each call.
    ``on_fold`` is invoked after each fold (for streaming results to disk so a run
    can resume). ``skip_subjects`` lets a resumed run avoid recomputing folds whose
    results were already saved.
    """
    skip = skip_subjects or set()
    results: list[FoldResult] = []
    for subject, train_idx, test_idx in iter_loso_folds(data.groups):
        if subject in skip:
            continue
        train_subjects = {int(s) for s in data.groups[train_idx]}
        test_subjects = {int(s) for s in data.groups[test_idx]}
        # Structural leakage guard: the held-out subject must never appear in train.
        assert test_subjects == {subject}, f"test fold {subject} contaminated: {test_subjects}"
        assert train_subjects.isdisjoint(test_subjects), (
            f"subject {subject} present in both train and test"
        )

        estimator = estimator_factory()
        estimator.fit(data.x[train_idx], data.y[train_idx])
        y_true = data.y[test_idx]
        y_pred = estimator.predict(data.x[test_idx])
        result = FoldResult(
            subject=subject,
            n_trials=int(test_idx.size),
            accuracy=accuracy(y_true, y_pred),
            y_true=y_true,
            y_pred=y_pred,
        )
        results.append(result)
        if on_fold is not None:
            on_fold(result)
    return results
