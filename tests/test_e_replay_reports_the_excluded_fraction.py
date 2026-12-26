"""`masked_fraction` was a constant 0.0, in the one report that exists to state it.

docs/evaluation-plan.md rule 2: "Non-mature events are *excluded*, never imputed as
negatives. Report the excluded fraction; a backtest excluding >20% of events is too
immature to believe." `ReplayResult.budget_point` applied the maturity mask itself
and then called `pr_at_alert_budget(s[m], y[m], budget)` without it, so the metric
rebuilt an all-True mask and `1.0 - m.mean()` was 0.0 for every row of the replay
report -- including the run where the mask dropped every event.
"""

from __future__ import annotations

import numpy as np
import pytest

from fraudstream.backtest.replay import ReplayResult, run_replay
from fraudstream.model.iforest import IsolationForestDetector
from fraudstream.scorer.engine import ScoreEngine
from fraudstream.stream.records import Transaction


def _events(n: int = 300, base: float = 1_600_000_000.0):
    rng = np.random.default_rng(3)
    return [
        (Transaction(txn_id=f"t{i}", ts=base + i * 10.0, amount=float(rng.lognormal(3, 1)),
                     card_id=f"c{i % 20}", merchant_id="m0"),
         int(i % 50 == 0))
        for i in range(n)
    ]


def _replay(lag_seconds: float) -> ReplayResult:
    engine = ScoreEngine([IsolationForestDetector(version="untrained")], {"iforest": 1.0})
    return run_replay(_events(), engine, lag_seconds=lag_seconds)


def _point(res: ReplayResult, budget: float = 0.05):
    return res.budget_point(float(res.ts.min()), float(res.ts.max()) + 1, budget)


def test_the_excluded_fraction_is_reported_not_assumed_zero():
    """lag 1500 s over a 3000 s stream: exactly half the events are not yet mature."""
    res = _replay(1500.0)
    _, _, mask = res.eval_slice(float(res.ts.min()), float(res.ts.max()) + 1)
    point = _point(res)
    assert point.n_evaluable == int(mask.sum())
    assert point.masked_fraction == pytest.approx(float(1.0 - mask.mean()))
    assert point.masked_fraction == 0.5


def test_a_window_where_nothing_has_matured_reports_one():
    """The shipped report printed 0.0 -- "nothing excluded" -- for this case."""
    point = _point(_replay(100_000.0))
    assert point.n_evaluable == 0
    assert point.masked_fraction == 1.0


def test_a_mature_window_reports_only_the_labels_that_never_arrived():
    """lag 0 still leaves the stream's last event unlanded, and the field must say so.

    Pre-fix this reported 0.0 -- "nothing excluded" -- for a window where exactly one
    event had no landing time inside it.
    """
    res = _replay(0.0)
    _, _, mask = res.eval_slice(float(res.ts.min()), float(res.ts.max()) + 1)
    assert not mask.all()
    assert _point(res).masked_fraction == pytest.approx(float(1.0 - mask.mean()))


def test_a_wider_maturity_window_raises_the_reported_fraction():
    res = _replay(0.0)
    end = float(res.ts.max()) + 1
    narrow = res.budget_point(float(res.ts.min()), end, 0.05, maturity_window=0.0)
    wide = res.budget_point(float(res.ts.min()), end, 0.05, maturity_window=2000.0)
    assert wide.masked_fraction > narrow.masked_fraction
    assert wide.n_evaluable < narrow.n_evaluable
