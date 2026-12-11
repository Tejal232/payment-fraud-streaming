"""Torch members: focal loss behavior and AE error ranking. Skipped if no torch."""
from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")


def test_focal_loss_downweights_easy_negatives() -> None:
    from fraudstream.model.mlp import focal_loss_ce

    logits = torch.zeros(1000, requires_grad=True)
    y = torch.zeros(1000)
    y[:5] = 1.0
    ce = torch.nn.functional.binary_cross_entropy_with_logits(logits, y).item()
    fl = focal_loss_ce(logits, y, gamma=2.0).item()
    assert fl < ce  # mass of easy negatives shrinks; signal concentrates on frauds


def test_mlp_updates_raise_fraud_scores_after_labeled_fit() -> None:
    from fraudstream.model.mlp import FraudMLPDetector

    rng = np.random.default_rng(0)
    x = rng.normal(0, 1, (400, 6))
    y = (rng.random(400) < 0.05).astype(int)
    x[y == 1] += 2.5  # separable-ish signal for a smoke test
    det = FraudMLPDetector(seed=0)
    det.fit(x, y, steps=60)
    scores = det.score(x)
    assert scores[y == 1].mean() > scores[y == 0].mean()


def test_autoencoder_scores_anomalies_higher() -> None:
    from fraudstream.model.autoencoder import AutoencoderDetector

    rng = np.random.default_rng(1)
    x = rng.normal(0, 0.3, (500, 9))
    det = AutoencoderDetector(epochs=10, seed=0).fit(x)
    far = np.full((4, 9), 3.0)
    assert det.score(far).min() > det.score(x[:4]).max() - 0.5  # loose smoke bound
