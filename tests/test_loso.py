"""LOSO fold construction and the structural no-leakage guarantee. No training."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from eegnet_mi.data.dataset import TrialSet
from eegnet_mi.validation.loso import iter_loso_folds, run_loso


def test_every_subject_held_out_exactly_once(trialset: TrialSet) -> None:
    held_out = [s for s, _, _ in iter_loso_folds(trialset.groups)]
    assert sorted(held_out) == trialset.subjects


def test_train_and_test_indices_are_disjoint_and_cover_all(trialset: TrialSet) -> None:
    n = trialset.n_trials
    for subject, train_idx, test_idx in iter_loso_folds(trialset.groups):
        assert set(train_idx).isdisjoint(set(test_idx))
        assert len(train_idx) + len(test_idx) == n
        # The test fold is exactly the held-out subject's trials, nothing else.
        assert set(trialset.groups[test_idx]) == {subject}
        assert subject not in set(trialset.groups[train_idx])


class _MajorityClassifier:
    """Trivial estimator: learns the training majority label, predicts it always."""

    def __init__(self) -> None:
        self.label = 0

    def fit(self, x: NDArray[np.float32], y: NDArray[np.int64]) -> _MajorityClassifier:
        self.label = int(np.bincount(y).argmax())
        return self

    def predict(self, x: NDArray[np.float32]) -> NDArray[np.int64]:
        return np.full(x.shape[0], self.label, dtype=np.int64)


def test_run_loso_produces_one_result_per_subject(trialset: TrialSet) -> None:
    results = run_loso(trialset, _MajorityClassifier)
    assert [r.subject for r in results] == trialset.subjects
    assert all(0.0 <= r.accuracy <= 1.0 for r in results)


def test_run_loso_respects_skip_subjects(trialset: TrialSet) -> None:
    skip = {trialset.subjects[0], trialset.subjects[1]}
    results = run_loso(trialset, _MajorityClassifier, skip_subjects=skip)
    assert skip.isdisjoint({r.subject for r in results})
