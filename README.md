# eegnet-motor-imagery

A reproducible leave-one-subject-out (LOSO) benchmark of **EEGNet**, a compact
CNN for EEG, on binary motor imagery: imagined left-fist vs right-fist movement
from the PhysioNet EEG Motor Movement/Imagery dataset (eegbci). EEGNet is
implemented from scratch in PyTorch and compared, under the identical protocol,
against a classical CSP + LDA baseline.

The point of the repository is the validation discipline: a subject's trials
never appear on both sides of a fold, so the reported accuracy reflects
generalization to unseen people, not memorization of them.

## What this is

- Binary task: imagined left fist vs right fist, eegbci runs 4, 8, 12 (the
  imagined-fist runs; the real-movement runs are deliberately not used).
- Data pipeline built on [tidyeeg](https://github.com/jplgarin/tidyeeg) for
  loading and standardization, with band-pass, event extraction, and epoching
  added here.
- EEGNet-8,2 written from scratch (`src/eegnet_mi/models/eegnet.py`).
- LOSO harness with structural leakage prevention and per-subject metrics.
- CSP + LDA baseline under the same folds.

## Install

Python 3.10+. PyTorch is a real dependency here (this is a deep-learning repo);
everything else is light.

```bash
pip install -e .
# development extras (ruff, mypy, pytest)
pip install -e ".[dev]"
```

This pulls `tidyeeg` directly from its public git repository.

## Data pipeline

For each subject and each run in {4, 8, 12}:

1. `tidyeeg.load_edf` reads the EDF; `tidyeeg.standardize` applies the
   `standard_1020` montage, an average reference, and resamples to 128 Hz.
2. Event onsets (T1, T2) are read from the EDF with MNE and kept in seconds.
   tidyeeg v0.1 does not carry annotations, so this step lives here rather than
   in tidyeeg. The mapping is asserted, not assumed: **T1 -> left fist (0)**,
   **T2 -> right fist (1)**, T0 (rest) is dropped.
3. A shared 4-40 Hz zero-phase band-pass is applied (same band for both models).
4. Trials are cut over `[0.0, 4.0)` s relative to onset: 512 samples at 128 Hz.

The result is the single contract every downstream component consumes:

```
TrialSet.x      : float32 (n_trials, 64, 512)
TrialSet.y      : int64   (n_trials,)   # 0 = left, 1 = right
TrialSet.groups : int64   (n_trials,)   # subject id, the LOSO key
```

EEGNet receives `(n_trials, 1, 64, 512)` after per-trial channel-wise z-scoring;
CSP + LDA receives the band-passed `(n_trials, 64, 512)` trials directly.

### Subjects

The cohort is S001-S109 minus three recordings stored at 128 Hz with ~5.125 s
task annotations instead of the cohort's 160 Hz / ~4.1 s, which break LOSO or
contaminate the protocol if left in:

| Subject | Reason |
|---------|--------|
| S088 | 128 Hz, ~5.125 s annotations, inconsistent with the 160 Hz cohort |
| S092 | 128 Hz, ~5.125 s annotations, inconsistent with the 160 Hz cohort |
| S100 | 128 Hz, ~5.125 s annotations, inconsistent with the 160 Hz cohort |

S104 was checked for the same defect and is consistent with the cohort
(160 Hz, 4.1 s), so it is kept. A runtime guard additionally rejects any subject
whose raw sampling rate is not 160 Hz, so a newly discovered bad recording
cannot slip through. Final cohort: **106 subjects**.

## Validation

Leave-one-subject-out. For each held-out subject the harness asserts the test
fold is exactly that subject and the training fold contains none of their trials
(`src/eegnet_mi/validation/loso.py`). Every estimator (EEGNet, CSP, LDA) is
rebuilt and refit per fold, so nothing learned on one fold's training subjects
leaks into its test subject.

Reported per benchmark:

- mean accuracy across subjects with a 95% confidence interval (normal
  approximation and a subject-level bootstrap),
- between-subject standard deviation,
- a confusion matrix pooled over all held-out trials.

## Results

### Headline (full LOSO, 106 subjects): still pending

The eventual headline is the mean LOSO accuracy of EEGNet across all 106 included
subjects, with the CSP + LDA baseline under the identical folds. That run trains
EEGNet 106 times and is a roughly 60-hour CPU job (see Runtime), so it is run
separately from CI and from this build. As of this writing it has not finished,
so the headline table below is still pending. The 20-subject subset results in
the next section are the current real numbers, and they are not a substitute for
the full-cohort headline.

```bash
python scripts/reproduce.py --config configs/eegbci_binary.yaml
```

The script prints the resolved config and the table below. Fill it from that run:

| Model | Mean LOSO accuracy | 95% CI | Between-subject std |
|-------|--------------------|--------|---------------------|
| EEGNet (this repo) | _pending full run_ | _pending full run_ | _pending full run_ |
| CSP + LDA (baseline) | _pending full run_ | _pending full run_ | _pending full run_ |

Based on the comparable published figures below, EEGNet is expected to land in
roughly the 0.65-0.70 cross-subject range, with CSP + LDA typically a little
lower. The repository reports whatever the run actually produces, not a target.

### LOSO on a 20-subject subset (subjects 1-20)

These are real LOSO results on subjects 1-20 (the excluded bad subjects are not
in this range), at 100 epochs, 4-40 Hz band, 0-4 s window, 128 Hz. This is a
20-subject subset, not the full 106-subject cohort, and it is reported here as
the current evidence while the full-cohort headline above is still running.

| Model | Mean LOSO accuracy | 95% CI (bootstrap) | Between-subject std |
|-------|--------------------|--------------------|---------------------|
| EEGNet (this repo) | 0.693 | [0.637, 0.750] | 0.133 |
| CSP + LDA (baseline) | 0.540 | [0.522, 0.559] | 0.043 |

Confusion matrices pooled over all held-out trials (rows true left/right, columns
predicted left/right):

```
EEGNet              CSP + LDA
        pred L  pred R          pred L  pred R
true L    324     131    true L    266     189
true R    145     300    true R    225     220
```

Observations, kept honest:

- EEGNet at 0.693 sits inside the expected 0.65-0.70 cross-subject range and near
  the comparable 68.4% from Sensors 23(18):7908 (2023). That paper's number comes
  from a weaker pooled split rather than strict LOSO (see the comparison section),
  so it is a reference point, not a head-to-head result.
- EEGNet beats the CSP + LDA baseline by about 15 points. CSP + LDA collapses
  toward majority-class prediction on several subjects under cross-subject
  transfer (visible in the per-subject confusion matrices), which is why its
  pooled accuracy sits near chance. This is a real limitation of the baseline
  worth stating, not hiding.
- Between-subject variance is high (std 0.133, per-subject accuracy ranging from
  0.47 to 0.91). That spread is an honest reflection of how hard cross-subject
  motor imagery is, not a measurement artifact.

### Smoke sanity check (4 subjects, not the headline)

This is a plumbing check that the full pipeline runs end to end, not a
performance result. With only three training subjects per fold, cross-subject
motor imagery is at chance, which is exactly what a 4-subject subset shows:

```
EEGNet   : mean 0.467, between-subject std 0.091, 95% CI [0.378, 0.556]
CSP+LDA  : mean 0.500, between-subject std 0.013, 95% CI [0.487, 0.513]
```

Reproduce with `python scripts/reproduce.py --smoke`. It is reported here only to
show the harness, metrics, confusion matrix, and resumable CSV output working.

## Comparison to published numbers

Every figure here is from a source checked for this specific task and protocol.
Where a precise like-for-like number is not available, an honest range is given
rather than a borrowed one.

- **Architecture source.** EEGNet is from Lawhern et al., "EEGNet: A Compact
  Convolutional Network for EEG-based Brain-Computer Interfaces", J. Neural Eng.
  15(5):056013, 2018 ([DOI](https://doi.org/10.1088/1741-2552/aace8c)). That
  paper validated EEGNet on P300, ERN, MRCP, and SMR (BCI Competition IV-2a),
  **not** on PhysioNet eegbci, so no eegbci number is attributed to it.

- **Comparable cross-subject eegbci figure.** The most directly comparable
  published result is from a multi-branch CNN study on the same imagined
  left/right fist eegbci task: it reports an **EEGNet cross-subject baseline of
  68.4%** (and 87.8% for its own model) on the imagined subset. Source: "Enhancing
  Cross-Subject Motor Imagery Classification in EEG-Based Brain-Computer
  Interfaces by Using Multi-Branch CNN", Sensors 23(18):7908, 2023
  ([article](https://www.mdpi.com/1424-8220/23/18/7908),
  [PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC10536894/)). Caveat on protocol:
  that study uses a pooled 70/10/20 random split across subjects, which is a
  weaker leakage control than the strict leave-one-subject-out used here, so it
  is a related but not identical protocol. Treat it as a reference point, not a
  head-to-head LOSO comparison.

Taken together, comparable cross-subject EEGNet accuracy on this binary eegbci
task sits in roughly the **0.65-0.70** range. A strict-LOSO number is expected to
land near or modestly below that, because LOSO removes the cross-subject leakage
a pooled split can leave in. The headline table above reports what this
implementation actually achieves under strict LOSO.

## Runtime

Measured on the reference machine: an 8-core x86-64 CPU (WSL2 Linux), CPU-only
PyTorch, no GPU. Peak memory stays under ~0.9 GB.

| What | Measurement |
|------|-------------|
| Smoke run, 4 subjects, both models, incl. first-time download | 6m 45s wall |
| Smoke compute only, 4 subjects, EEGNet, data cached | 4m 41s wall |
| One full-size EEGNet fold (training on ~4,725 trials, 100 epochs) | ~35 min |

The full 106-subject LOSO trains EEGNet once per fold, so at 100 epochs it is
about **60 hours** on this 8-core CPU (extrapolated from the measured per-fold
cost above, not a measured full run; CSP + LDA adds little). This is why the run
is resumable rather than a single sitting:

- `--resume` continues from the per-fold CSVs, so the run can be done in chunks.
- Lower `train.epochs` in the config, or pass `--subjects`, to trade fidelity for
  time on modest hardware. Per-epoch cost is ~21 s per fold on this machine, so
  runtime scales linearly with epochs and with the number of subjects.

A faster CPU or a GPU reduces this proportionally.

## Reproducing

```bash
# Full headline LOSO over all 106 subjects (slow; resumable)
python scripts/reproduce.py --config configs/eegbci_binary.yaml

# Resume an interrupted run from the per-fold CSVs
python scripts/reproduce.py --resume

# Fast sanity check on a documented 4-subject subset (not the headline)
python scripts/reproduce.py --smoke

# Only one model
python scripts/reproduce.py --model csp
```

The script prints the resolved configuration it ran, streams each fold to
`results/<model>_folds.csv`, and resumes from those files. Seeds are fixed
(`config.seed`) and CPU kernels are forced deterministic.

## Development

```bash
ruff check .
mypy
pytest
```

Tests are offline and deterministic: they exercise pipeline shapes, the EEGNet
forward pass, the weight constraints, the LOSO splitter, and metrics on small
synthetic tensors. No dataset is downloaded and no model is trained in the suite.

## Limitations

- Binary left/right imagery only. Four-class motor imagery, a BCI Competition
  IV-2a comparison, hyperparameter tuning, and visualizing learned spatial
  filters and saliency are deferred to later phases.
- eegbci provides roughly 45 trials per subject for this task, so per-subject
  accuracy is noisy; the between-subject CI reflects that.
- Cross-subject (LOSO) motor imagery is intrinsically hard and lower than
  within-subject or subject-calibrated numbers, which are not directly
  comparable and are not used here.

## License

MIT. See [LICENSE](LICENSE).
