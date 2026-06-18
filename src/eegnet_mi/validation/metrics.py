"""Per-fold results and their aggregation across subjects.

The honest summary statistic for LOSO is the spread across subjects, not a pooled
trial count: subjects vary a lot, and averaging per-subject accuracies with a
confidence interval reflects that variance. Both a normal-approximation interval
and a subject-level bootstrap interval are reported so neither assumption stands
alone, alongside the confusion matrix pooled over all held-out trials.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from sklearn.metrics import confusion_matrix


@dataclass(frozen=True)
class FoldResult:
    subject: int
    n_trials: int
    accuracy: float
    y_true: NDArray[np.int64]
    y_pred: NDArray[np.int64]


@dataclass(frozen=True)
class LosoSummary:
    n_subjects: int
    mean_accuracy: float
    std_accuracy: float  # between-subject standard deviation
    ci95_normal: tuple[float, float]
    ci95_bootstrap: tuple[float, float]
    confusion: NDArray[np.int64]  # 2x2, rows = true {0,1}, cols = predicted {0,1}


def accuracy(y_true: NDArray[np.int64], y_pred: NDArray[np.int64]) -> float:
    if y_true.size == 0:
        raise ValueError("accuracy of an empty fold is undefined")
    return float(np.mean(y_true == y_pred))


def _bootstrap_ci(
    values: NDArray[np.float64], n_boot: int, seed: int
) -> tuple[float, float]:
    """Percentile 95% CI of the mean by resampling subjects with replacement."""
    rng = np.random.default_rng(seed)
    n = values.size
    means = np.array([values[rng.integers(0, n, n)].mean() for _ in range(n_boot)])
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(lo), float(hi)


def summarize(
    results: list[FoldResult], n_boot: int = 10_000, seed: int = 0
) -> LosoSummary:
    """Aggregate per-fold results into the headline statistics."""
    if not results:
        raise ValueError("no fold results to summarize")
    accs = np.array([r.accuracy for r in results], dtype=np.float64)
    n = accs.size
    mean = float(accs.mean())
    # ddof=1: these subjects are a sample, so use the unbiased between-subject std.
    std = float(accs.std(ddof=1)) if n > 1 else 0.0
    sem = std / np.sqrt(n) if n > 1 else 0.0
    ci_normal = (mean - 1.96 * sem, mean + 1.96 * sem)
    ci_boot = _bootstrap_ci(accs, n_boot, seed) if n > 1 else (mean, mean)

    y_true = np.concatenate([r.y_true for r in results])
    y_pred = np.concatenate([r.y_pred for r in results])
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1]).astype(np.int64)

    return LosoSummary(
        n_subjects=n,
        mean_accuracy=mean,
        std_accuracy=std,
        ci95_normal=ci_normal,
        ci95_bootstrap=ci_boot,
        confusion=cm,
    )
