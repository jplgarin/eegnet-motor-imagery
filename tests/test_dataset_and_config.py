"""TrialSet contract, subject list, config loading, and results round-trip."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from eegnet_mi.config import ExperimentConfig, from_dict, load_config
from eegnet_mi.data.dataset import TrialSet
from eegnet_mi.data.subjects import EXCLUDED_SUBJECTS, RUNS, included_subjects
from eegnet_mi.results_io import append_fold, load_folds
from eegnet_mi.validation.metrics import FoldResult


def test_trialset_rejects_length_mismatch() -> None:
    x = np.zeros((4, 8, 16), dtype=np.float32)
    y = np.zeros(3, dtype=np.int64)
    groups = np.zeros(4, dtype=np.int64)
    with pytest.raises(ValueError):
        TrialSet(x=x, y=y, groups=groups)


def test_included_subjects_excludes_bad_ones() -> None:
    subjects = included_subjects()
    assert RUNS == (4, 8, 12)
    for bad in EXCLUDED_SUBJECTS:
        assert bad not in subjects
    # 109 in the cohort minus the documented exclusions.
    assert len(subjects) == 109 - len(EXCLUDED_SUBJECTS)
    assert 104 in subjects  # checked and kept, see subjects.py


def test_config_defaults_and_yaml_match() -> None:
    cfg = from_dict({})
    assert isinstance(cfg, ExperimentConfig)
    assert cfg.runs == (4, 8, 12)
    assert cfg.preprocess.sfreq == 128.0
    assert cfg.epoch.tmax == 4.0


def test_config_rejects_unknown_keys() -> None:
    with pytest.raises(ValueError):
        from_dict({"model": {"nope": 1}})


def test_repo_config_loads() -> None:
    path = Path(__file__).resolve().parents[1] / "configs" / "eegbci_binary.yaml"
    cfg = load_config(path)
    assert cfg.runs == (4, 8, 12)
    assert cfg.preprocess.l_freq == 4.0
    assert cfg.preprocess.h_freq == 40.0


def test_results_io_round_trip(tmp_path: Path) -> None:
    path = tmp_path / "folds.csv"
    y_true = np.array([0, 0, 1, 1], dtype=np.int64)
    y_pred = np.array([0, 1, 1, 1], dtype=np.int64)
    original = FoldResult(subject=7, n_trials=4, accuracy=0.75, y_true=y_true, y_pred=y_pred)
    append_fold(path, original)
    (reloaded,) = load_folds(path)
    assert reloaded.subject == 7
    assert reloaded.accuracy == 0.75
    # Counts must reconstruct to the same confusion structure.
    assert int(np.sum((reloaded.y_true == 0) & (reloaded.y_pred == 1))) == 1
