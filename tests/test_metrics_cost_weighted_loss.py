"""Cost-weighted loss must equal the hand-computed confusion-matrix math."""
from __future__ import annotations

import numpy as np

from fraudstream.backtest.metrics import cost_weighted_loss


def test_manual_cost_reconciliation() -> None:
    # 1000 events, 10 frauds ranked top by a perfect model, budget 1% = 10 alerts
    n = 1000
    y = np.zeros(n, dtype=int)
    y[:10] = 1
    s = np.linspace(1.0, 0.0, n)
    loss = cost_weighted_loss(s, y, budget=0.01, cost_fraud_missed=120.0, cost_alert=8.0)
    expected = (0 * 120.0 + 10 * 8.0) / n  # zero FN, ten reviews
    assert abs(loss - expected) < 1e-9


def test_missed_fraud_dominates_when_model_is_silent() -> None:
    n = 1000
    y = np.zeros(n, dtype=int)
    y[:10] = 1
    s = np.zeros(n)  # no signal: 1% budget alerts on tie-broken garbage
    loss = cost_weighted_loss(s, y, budget=0.01, cost_fraud_missed=120.0, cost_alert=8.0)
    assert loss > 0.0  # TARGET regime: this floor is what the ensemble must beat
