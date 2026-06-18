"""Reproduce the headline LOSO numbers and print the config that produced them.

Full LOSO over the whole cohort trains EEGNet once per held-out subject and is
slow on CPU (hours); see the README for the measured runtime. The run streams
each fold to a CSV and resumes from it, and ``--smoke`` restricts the cohort to a
few subjects for a quick end-to-end check that is explicitly not the headline.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path

from .baseline import make_csp_lda
from .config import ExperimentConfig, load_config
from .data import build_trialset, included_subjects
from .data.dataset import TrialSet
from .results_io import append_fold, load_folds
from .training import EEGNetClassifier, set_seed
from .validation import FoldResult, LosoSummary, run_loso, summarize

# A fixed, documented subset for a fast end-to-end check. Not a reported result.
SMOKE_SUBJECTS = [1, 2, 3, 4]

DEFAULT_CONFIG = Path(__file__).resolve().parents[2] / "configs" / "eegbci_binary.yaml"


def _run_model(
    name: str,
    data: TrialSet,
    factory: object,
    out_dir: Path,
    cfg: ExperimentConfig,
    resume: bool,
) -> LosoSummary:
    csv_path = out_dir / f"{name}_folds.csv"
    prior: list[FoldResult] = load_folds(csv_path) if resume else []
    done = {r.subject for r in prior}
    if prior:
        print(f"  resuming {name}: {len(done)} folds already on disk")

    def on_fold(result: FoldResult) -> None:
        append_fold(csv_path, result)
        print(f"  [{name}] subject {result.subject:>3}: acc={result.accuracy:.3f}")

    fresh = run_loso(data, factory, on_fold=on_fold, skip_subjects=done)  # type: ignore[arg-type]
    return summarize(prior + fresh, seed=cfg.seed)


def _print_summary(name: str, s: LosoSummary) -> None:
    cm = s.confusion
    print(f"\n=== {name} (LOSO over {s.n_subjects} subjects) ===")
    print(f"  mean accuracy      : {s.mean_accuracy:.4f}")
    print(f"  between-subject std: {s.std_accuracy:.4f}")
    print(
        f"  95% CI (normal)    : [{s.ci95_normal[0]:.4f}, {s.ci95_normal[1]:.4f}]"
    )
    print(
        f"  95% CI (bootstrap) : [{s.ci95_bootstrap[0]:.4f}, {s.ci95_bootstrap[1]:.4f}]"
    )
    print("  confusion matrix (rows=true L/R, cols=pred L/R):")
    print(f"    {cm[0, 0]:>5} {cm[0, 1]:>5}")
    print(f"    {cm[1, 0]:>5} {cm[1, 1]:>5}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Reproduce the eegbci LOSO benchmark.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument(
        "--model", choices=["eegnet", "csp", "both"], default="both"
    )
    parser.add_argument("--output", type=Path, default=Path("results"))
    parser.add_argument(
        "--smoke", action="store_true", help="run a small subject subset (not the headline)"
    )
    parser.add_argument(
        "--subjects",
        type=str,
        default=None,
        help="comma-separated subject ids to override the cohort",
    )
    parser.add_argument(
        "--resume", action="store_true", help="skip folds already saved to the output CSVs"
    )
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    set_seed(cfg.seed)

    if args.subjects:
        subjects = [int(s) for s in args.subjects.split(",")]
    elif args.smoke:
        subjects = SMOKE_SUBJECTS
    else:
        subjects = included_subjects()

    mode = "SMOKE" if args.smoke else "FULL"
    print(f"Configuration ({mode} run, {len(subjects)} subjects):")
    for key, value in asdict(cfg).items():
        print(f"  {key}: {value}")
    if args.smoke:
        print("NOTE: smoke run on a subject subset. This is not the reported headline number.")

    print("\nBuilding trials (downloads eegbci on first run)...")
    data = build_trialset(
        cfg,
        subjects,
        progress=lambda s, i, n: print(f"  loaded subject {s:>3} ({i}/{n})"),
    )
    print(
        f"Trials: {data.n_trials} | channels: {data.n_channels} | "
        f"samples: {data.n_times} | subjects: {len(data.subjects)}"
    )

    args.output.mkdir(parents=True, exist_ok=True)
    summaries: dict[str, LosoSummary] = {}
    if args.model in ("eegnet", "both"):
        summaries["EEGNet"] = _run_model(
            "eegnet", data, lambda: EEGNetClassifier(cfg), args.output, cfg, args.resume
        )
    if args.model in ("csp", "both"):
        summaries["CSP+LDA"] = _run_model(
            "csp",
            data,
            lambda: make_csp_lda(cfg.baseline.csp_components),
            args.output,
            cfg,
            args.resume,
        )

    for name, summary in summaries.items():
        _print_summary(name, summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
