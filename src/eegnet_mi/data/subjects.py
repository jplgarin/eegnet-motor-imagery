"""Fixed run and subject lists for the eegbci binary motor imagery benchmark.

The exclusions are part of the contract, not an implementation detail. Some
eegbci recordings were stored at a different sampling rate or carry annotation
timing that does not match the rest of the cohort. Left in, they either break
leave-one-subject-out midway or silently contaminate the protocol, so they are
named here with a reason and filtered up front. A runtime guard
(see :mod:`eegnet_mi.data.eegbci`) additionally rejects any subject whose raw
sampling rate is not the expected 160 Hz, so a newly discovered bad recording
cannot slip through.
"""

from __future__ import annotations

# Imagined left-vs-right fist runs. The real-movement runs (3, 7, 11) are never
# used: the benchmark must be motor imagery to be comparable to the literature.
RUNS: tuple[int, ...] = (4, 8, 12)

# The full PhysioNet cohort is S001..S109.
_ALL_SUBJECTS: tuple[int, ...] = tuple(range(1, 110))

EXPECTED_SFREQ: float = 160.0

# Subject -> reason for exclusion. Kept explicit so the README and the code agree.
# These three were recorded at 128 Hz with ~5.125 s task annotations instead of
# the cohort's 160 Hz / ~4.1 s, verified by reading the runs directly. S104 was
# checked for the same defect and is consistent with the cohort (160 Hz, 4.1 s),
# so it is kept.
EXCLUDED_SUBJECTS: dict[int, str] = {
    88: "recorded at 128 Hz with ~5.125 s task annotations, inconsistent with the 160 Hz cohort",
    92: "recorded at 128 Hz with ~5.125 s task annotations, inconsistent with the 160 Hz cohort",
    100: "recorded at 128 Hz with ~5.125 s task annotations, inconsistent with the 160 Hz cohort",
}


def included_subjects() -> list[int]:
    """Return the fixed, ordered list of subjects used by the benchmark."""
    return [s for s in _ALL_SUBJECTS if s not in EXCLUDED_SUBJECTS]
