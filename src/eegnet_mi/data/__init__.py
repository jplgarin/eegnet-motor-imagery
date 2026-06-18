"""Data pipeline: eegbci load via tidyeeg, then band-pass, events, and epoching here."""

from __future__ import annotations

from .dataset import TrialSet, build_trialset
from .subjects import EXCLUDED_SUBJECTS, RUNS, included_subjects

__all__ = [
    "EXCLUDED_SUBJECTS",
    "RUNS",
    "TrialSet",
    "build_trialset",
    "included_subjects",
]
