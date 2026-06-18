"""Typed experiment configuration loaded from YAML.

The config is the single source of truth for the numbers that define the
benchmark (runs, band, epoch window, model size, training budget, seed). The
reproduction script prints the resolved config so any reported result can be
traced back to exactly the settings that produced it.
"""

from __future__ import annotations

from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class PreprocessConfig:
    sfreq: float = 128.0  # resample target; 128 Hz aligns with the original EEGNet setup
    montage: str = "standard_1020"
    reference: str = "average"
    l_freq: float = 4.0  # shared band-pass low edge, applied before both models
    h_freq: float = 40.0  # shared band-pass high edge


@dataclass(frozen=True)
class EpochConfig:
    tmin: float = 0.0  # seconds relative to cue onset
    tmax: float = 4.0  # imagery annotations in eegbci last ~4.1 s


@dataclass(frozen=True)
class ModelConfig:
    f1: int = 8  # temporal filters
    depth: int = 2  # depthwise multiplier; F2 = f1 * depth
    kernel_length: int = 64  # ~half the sampling rate, captures slow rhythms
    dropout: float = 0.25


@dataclass(frozen=True)
class TrainConfig:
    epochs: int = 100
    batch_size: int = 64
    lr: float = 1e-3
    weight_decay: float = 0.0
    device: str = "cpu"


@dataclass(frozen=True)
class BaselineConfig:
    csp_components: int = 6


@dataclass(frozen=True)
class ExperimentConfig:
    seed: int = 1
    runs: tuple[int, ...] = (4, 8, 12)
    preprocess: PreprocessConfig = field(default_factory=PreprocessConfig)
    epoch: EpochConfig = field(default_factory=EpochConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    baseline: BaselineConfig = field(default_factory=BaselineConfig)


_SUBCONFIGS: dict[str, type] = {
    "preprocess": PreprocessConfig,
    "epoch": EpochConfig,
    "model": ModelConfig,
    "train": TrainConfig,
    "baseline": BaselineConfig,
}


def _build_sub(cls: type, raw: dict[str, Any]) -> Any:
    known = {f.name for f in fields(cls)}
    unknown = set(raw) - known
    if unknown:
        raise ValueError(f"Unknown keys for {cls.__name__}: {sorted(unknown)}")
    return cls(**raw)


def from_dict(raw: dict[str, Any]) -> ExperimentConfig:
    """Build a config from a plain dict, validating keys and nesting."""
    raw = dict(raw)
    kwargs: dict[str, Any] = {}
    if "seed" in raw:
        kwargs["seed"] = int(raw.pop("seed"))
    if "runs" in raw:
        kwargs["runs"] = tuple(int(r) for r in raw.pop("runs"))
    for name, cls in _SUBCONFIGS.items():
        if name in raw:
            sub = raw.pop(name)
            if not isinstance(sub, dict):
                raise ValueError(f"Config section {name!r} must be a mapping")
            kwargs[name] = _build_sub(cls, sub)
    if raw:
        raise ValueError(f"Unknown top-level config keys: {sorted(raw)}")
    return ExperimentConfig(**kwargs)


def load_config(path: str | Path) -> ExperimentConfig:
    """Load and validate an experiment config from a YAML file."""
    with open(path, encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"Config root must be a mapping, got {type(raw).__name__}")
    return from_dict(raw)
