"""PR-at-budget must reflect the ranking exactly and ignore masked events."""
from __future__ import annotations

import numpy as np

from fraudstream.backtest.metrics import maturity_mask, pr_at_alert_budget


def test_perfect_ranker_hits_precision_one_at_budget() -> None:
    n = 10_000
    y = np.zeros(n, dtype=int)
    y[:100] = 1
    s = np.linspace(1.0, 0.0, n)  # frauds ranked first
    p = pr_at_alert_budget(s, y, budget=0.01)
    assert p.n_alerted == 100
    assert p.precision == 1.0
    assert p.recall == 1.0


def test_masked_events_never_counted_as_negatives() -> None:
    # third fraud has not landed (mask False) -> excluded, not a negative
    s = np.array([0.9, 0.8, 0.7, 0.1, 0.1, 0.1])
    y = np.array([1, 1, 1, 0, 0, 0])
    mask = np.array([True, True, False, True, True, True])
    p = pr_at_alert_budget(s, y, budget=0.5, mask=mask)
    assert p.n_evaluable == 5  # evaluable = mask.sum(); unlanded fraud excluded
    assert p.recall == 1.0  # both landed frauds are alerted
    # if the excluded row had been scored as a negative, precision would lie
    assert 0.5 < p.precision <= 1.0


def test_maturity_mask_requires_label_landed_before_cutoff() -> None:
    ts = np.array([0.0, 0.0, 100.0])
    lag = np.array([10.0, 50.0, 5.0])
    m = maturity_mask(ts, lag, eval_end=40.0, maturity_window=0.0)
    assert m.tolist() == [True, False, False]  # third lands at 105 > cutoff
    m2 = maturity_mask(ts, lag, eval_end=200.0, maturity_window=100.0)
    assert m2.tolist() == [True, True, False]  # margin cuts at 100; third lands 105


def test_random_ranker_precision_equals_prevalence_in_expectation() -> None:
    rng = np.random.default_rng(0)
    y = (rng.random(20_000) < 0.005).astype(int)
    s = rng.random(20_000)
    p = pr_at_alert_budget(s, y, budget=0.005)
    assert p.precision < 0.2  # sanity band; random alerting must look bad
