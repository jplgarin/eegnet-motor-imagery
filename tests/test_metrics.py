"""Accuracy and LOSO aggregation."""

from __future__ import annotations

import numpy as np

from eegnet_mi.validation.metrics import FoldResult, accuracy, summarize


def _fold(subject: int, acc: float, n: int = 10) -> FoldResult:
    n_correct = round(acc * n)
    y_true = np.zeros(n, dtype=np.int64)
    y_pred = np.array([0] * n_correct + [1] * (n - n_correct), dtype=np.int64)
    return FoldResult(subject=subject, n_trials=n, accuracy=acc, y_true=y_true, y_pred=y_pred)


def test_accuracy_basic() -> None:
    y_true = np.array([0, 1, 1, 0], dtype=np.int64)
    y_pred = np.array([0, 1, 0, 0], dtype=np.int64)
    assert accuracy(y_true, y_pred) == 0.75


def test_summary_mean_and_variance() -> None:
    results = [_fold(1, 0.6), _fold(2, 0.7), _fold(3, 0.8)]
    summary = summarize(results, n_boot=2000, seed=0)
    assert summary.n_subjects == 3
    assert abs(summary.mean_accuracy - 0.7) < 1e-9
    assert summary.std_accuracy > 0.0
    lo, hi = summary.ci95_normal
    assert lo < summary.mean_accuracy < hi


def test_confusion_matrix_pooled() -> None:
    y_true = np.array([0, 0, 1, 1], dtype=np.int64)
    y_pred = np.array([0, 1, 1, 1], dtype=np.int64)
    r = FoldResult(subject=1, n_trials=4, accuracy=0.75, y_true=y_true, y_pred=y_pred)
    cm = summarize([r]).confusion
    assert cm.tolist() == [[1, 1], [0, 2]]
