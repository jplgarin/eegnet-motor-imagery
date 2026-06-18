"""Train and predict with EEGNet for one LOSO fold.

This wraps the bare :class:`~eegnet_mi.models.eegnet.EEGNet` module in a small
fit/predict estimator so the LOSO harness can treat it the same way it treats the
scikit-learn CSP+LDA pipeline. Each fold gets a fresh instance, so nothing learned
on one fold's training subjects survives into another fold.
"""

from __future__ import annotations

import numpy as np
import torch
from numpy.typing import NDArray
from torch import Tensor, nn
from torch.utils.data import DataLoader, TensorDataset

from ..config import ExperimentConfig
from ..data.preprocess import standardize_per_trial
from ..models.eegnet import EEGNet


class EEGNetClassifier:
    """Fit/predict wrapper around EEGNet with deterministic training."""

    def __init__(self, cfg: ExperimentConfig) -> None:
        self.cfg = cfg
        self.device = torch.device(cfg.train.device)
        self.model: EEGNet | None = None

    def _to_input(self, x: NDArray[np.float32]) -> Tensor:
        # Per-trial standardization then the singleton conv channel: (n, 1, C, T).
        std = standardize_per_trial(x)
        return torch.from_numpy(std).unsqueeze(1).to(self.device)

    def fit(self, x: NDArray[np.float32], y: NDArray[np.int64]) -> EEGNetClassifier:
        cfg = self.cfg
        # Reseed per fold so the only thing that varies between folds is the data.
        torch.manual_seed(cfg.seed)
        generator = torch.Generator().manual_seed(cfg.seed)

        model = EEGNet(
            n_channels=x.shape[1],
            n_times=x.shape[2],
            f1=cfg.model.f1,
            depth=cfg.model.depth,
            kernel_length=cfg.model.kernel_length,
            dropout=cfg.model.dropout,
        ).to(self.device)

        inputs = self._to_input(x)
        targets = torch.from_numpy(y.astype(np.int64)).to(self.device)
        loader = DataLoader(
            TensorDataset(inputs, targets),
            batch_size=cfg.train.batch_size,
            shuffle=True,
            generator=generator,
        )
        optimizer = torch.optim.Adam(
            model.parameters(), lr=cfg.train.lr, weight_decay=cfg.train.weight_decay
        )
        loss_fn = nn.CrossEntropyLoss()

        model.train()
        for _ in range(cfg.train.epochs):
            for batch_x, batch_y in loader:
                optimizer.zero_grad()
                loss = loss_fn(model(batch_x), batch_y)
                loss.backward()
                optimizer.step()
                model.apply_max_norm()

        self.model = model
        return self

    def predict(self, x: NDArray[np.float32]) -> NDArray[np.int64]:
        if self.model is None:
            raise RuntimeError("predict called before fit")
        self.model.eval()
        with torch.no_grad():
            logits = self.model(self._to_input(x))
            preds = logits.argmax(dim=1).cpu().numpy()
        return np.asarray(preds, dtype=np.int64)
