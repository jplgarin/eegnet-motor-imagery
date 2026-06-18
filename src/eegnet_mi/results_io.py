"""Stream per-fold results to CSV so a long LOSO run can resume.

Each row stores the 2x2 confusion counts for one held-out subject, which is
enough to rebuild accuracy and the pooled confusion matrix exactly. Trial-level
labels are not stored because nothing downstream needs them, and the counts keep
a resumed run identical to an uninterrupted one.
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from .validation.metrics import FoldResult

_FIELDS = ["subject", "n_trials", "accuracy", "tn", "fp", "fn", "tp"]


def _counts(result: FoldResult) -> tuple[int, int, int, int]:
    t, p = result.y_true, result.y_pred
    tn = int(np.sum((t == 0) & (p == 0)))
    fp = int(np.sum((t == 0) & (p == 1)))
    fn = int(np.sum((t == 1) & (p == 0)))
    tp = int(np.sum((t == 1) & (p == 1)))
    return tn, fp, fn, tp


def append_fold(path: Path, result: FoldResult) -> None:
    """Append one fold's result, writing the header if the file is new."""
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists()
    tn, fp, fn, tp = _counts(result)
    with open(path, "a", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=_FIELDS)
        if new:
            writer.writeheader()
        writer.writerow(
            {
                "subject": result.subject,
                "n_trials": result.n_trials,
                "accuracy": f"{result.accuracy:.6f}",
                "tn": tn,
                "fp": fp,
                "fn": fn,
                "tp": tp,
            }
        )


def load_folds(path: Path) -> list[FoldResult]:
    """Reload previously saved folds, reconstructing label arrays from the counts."""
    if not path.exists():
        return []
    results: list[FoldResult] = []
    with open(path, newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            tn, fp, fn, tp = (int(row[k]) for k in ("tn", "fp", "fn", "tp"))
            # Rebuild equivalent label arrays: order is irrelevant to accuracy and
            # to the pooled confusion matrix, which are all that is recomputed.
            y_true = np.array([0] * (tn + fp) + [1] * (fn + tp), dtype=np.int64)
            y_pred = np.array(
                [0] * tn + [1] * fp + [0] * fn + [1] * tp, dtype=np.int64
            )
            results.append(
                FoldResult(
                    subject=int(row["subject"]),
                    n_trials=int(row["n_trials"]),
                    accuracy=float(row["accuracy"]),
                    y_true=y_true,
                    y_pred=y_pred,
                )
            )
    return results
