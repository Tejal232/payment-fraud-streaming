"""Replay is prequential: scoring must never see a label that has not landed.

Two guarantees:
1. Scores for identical streams are identical whether labels are streamed
   late vs never — i.e. ground truth cannot influence the score path.
2. eval_slice excludes not-yet-landed events instead of treating them as
   negatives (the central evaluation trap; docs/evaluation-plan.md).
"""
from __future__ import annotations

import numpy as np

from fraudstream.backtest.replay import run_replay
from fraudstream.model.iforest import IsolationForestDetector
from fraudstream.scorer.engine import ScoreEngine
from fraudstream.stream.records import Transaction


def _events(n: int = 300, base: float = 1_600_000_000.0):
    rng = np.random.default_rng(3)
    out = []
    for i in range(n):
        out.append((
            Transaction(txn_id=f"t{i}", ts=base + i * 10.0, amount=float(rng.lognormal(3, 1)),
                        card_id=f"c{i % 20}", merchant_id="m0"),
            int(i % 50 == 0),
        ))
    return out


def _engine() -> ScoreEngine:
    untrained = IsolationForestDetector(version="untrained")
    return ScoreEngine([untrained], {"iforest": 1.0})


def test_scores_independent_of_label_availability() -> None:
    ev = _events()
    a = run_replay(ev, _engine(), lag_seconds=50.0)
    b = run_replay(ev, _engine(), lag_seconds=1e18)  # labels effectively never land
    np.testing.assert_allclose(a.scores, b.scores)


def test_unlanded_events_are_masked_not_negative() -> None:
    ev = _events()
    res = run_replay(ev, _engine(), lag_seconds=100_000.0)
    end = float(res.ts.max()) + 1
    _, y, mask = res.eval_slice(float(res.ts.min()), end)
    assert mask.sum() < len(y)  # most labels unlanded
    # BudgetPoint on the masked set must report fewer evaluable rows than total
    point = res.budget_point(float(res.ts.min()), end, budget=0.05)
    assert point.n_evaluable == int(mask.sum())


def test_replay_requires_event_time_order() -> None:
    ev = _events(10)
    ev[3], ev[4] = ev[4], ev[3]
    try:
        run_replay(ev, _engine())
        raise AssertionError("out-of-order stream must raise")
    except AssertionError as exc:
        assert "event-time" in str(exc) or "event-time" in repr(exc.__cause__ or "")
