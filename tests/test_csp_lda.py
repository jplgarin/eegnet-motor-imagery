"""CSP+LDA baseline fits and predicts on a tiny synthetic set. Offline, fast."""

from __future__ import annotations

import numpy as np

from eegnet_mi.baseline import make_csp_lda


def test_csp_lda_fit_predict_shapes_and_separability() -> None:
    rng = np.random.default_rng(3)
    n_per_class, n_ch, n_t = 20, 8, 128
    t = np.arange(n_t)
    # Two classes differ in which channel carries a 10 Hz rhythm, which is exactly
    # the variance structure CSP is designed to separate.
    tone = np.sin(2 * np.pi * 10 * t / n_t)
    x0 = rng.standard_normal((n_per_class, n_ch, n_t))
    x0[:, 0, :] += tone
    x1 = rng.standard_normal((n_per_class, n_ch, n_t))
    x1[:, 1, :] += tone
    x = np.concatenate([x0, x1]).astype(np.float32)
    y = np.array([0] * n_per_class + [1] * n_per_class, dtype=np.int64)

    model = make_csp_lda(n_components=4).fit(x, y)
    preds = model.predict(x)
    assert preds.shape == (2 * n_per_class,)
    assert set(np.unique(preds)).issubset({0, 1})
    # On training data this easy problem should be well above chance.
    assert np.mean(preds == y) > 0.7
