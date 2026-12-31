"""A fused score has to mean something when one event is scored at a time.

The prequential replay calls ``engine.score_batch([snap])`` per event, and the live
consumer polls whatever the broker has -- often one record. Fusion ranked *inside* the
batch, and one value is always rank 1 of 1, so every transaction fused to exactly 0.5:
the score vector was a constant, the ``>= 0.5`` alert gate was unconditionally true, and
``pr_at_alert_budget`` broke its ties by arrival order and reported the base rate as
precision. Calibrating each member against its own recent score history keeps the
cross-model comparability the rank trick exists for, and stays strictly ordered in the
tail where the budget selects.
"""

from __future__ import annotations

import numpy as np

from fraudstream.alerts.notifier import run_alert_loop
from fraudstream.backtest.metrics import pr_at_alert_budget
from fraudstream.backtest.replay import run_replay
from fraudstream.config import get_settings
from fraudstream.features.online import PointInTimeFeatureStore, snapshot_many
from fraudstream.scorer.engine import ScoreEngine
from fraudstream.scorer.fusion import REFERENCE_WARMUP, fuse, rank_norm
from fraudstream.stream.broker import InMemoryClient
from fraudstream.stream.records import ScoreRecord, Transaction

WEIGHTS = {"iforest": 0.5, "ae": 0.3, "mlp": 0.2}
T0 = 1_600_000_000.0


class _AmountDetector:
    """A *trained* member: monotone in the raw amount feature (column 0)."""

    def __init__(self, name: str, gain: float) -> None:
        self.name = name
        self.version = "v1"
        self.gain = gain

    def score(self, x: np.ndarray) -> np.ndarray:
        return self.gain * np.asarray(x, dtype=float)[:, 0]


def _engine() -> ScoreEngine:
    return ScoreEngine(
        [_AmountDetector("iforest", 1.0), _AmountDetector("ae", 2.0), _AmountDetector("mlp", 0.5)],
        WEIGHTS,
    )


def _snaps(amounts: list[float]) -> list:
    store = PointInTimeFeatureStore()
    return snapshot_many(
        store,
        [
            Transaction(txn_id=f"t{i}", ts=T0 + i, amount=a, card_id="c1", merchant_id="m1")
            for i, a in enumerate(amounts)
        ],
    )


def _fused_along(eng: ScoreEngine, amounts: list[float]) -> list[float]:
    """One event per ``score_batch`` call -- exactly the replay's shape."""
    return [float(eng.score_batch([s])[0].per_model["fused"]) for s in _snaps(amounts)]


def test_rank_norm_against_a_reference_ignores_batch_mates() -> None:
    ref = np.linspace(1.0, 9.0, REFERENCE_WARMUP)
    alone = rank_norm(np.array([50.0]), ref)
    with_company = rank_norm(np.array([50.0, 0.5]), ref)[0]
    assert alone == with_company  # the score describes the event, not its neighbours
    assert alone[0] > rank_norm(np.array([0.5]), ref)[0]


def test_warmed_single_event_batches_separate_a_small_charge_from_a_large_one() -> None:
    rng = np.random.default_rng(1)
    probe = [1.0, 5.0, 50.0, 5_000.0, 9_000.0]
    fused = _fused_along(_engine(), list(rng.lognormal(3.0, 0.4, REFERENCE_WARMUP + 8)) + probe)
    tail = fused[-len(probe):]
    assert len(set(tail)) == len(probe), f"fusion collapsed to {set(tail)}"
    assert tail == sorted(tail)
    assert not all(abs(v - 0.5) < 1e-9 for v in fused)


def test_cold_stream_falls_back_to_batch_ranks() -> None:
    """Before warm-up there is no distribution to calibrate against -- say so."""
    fused = _fused_along(_engine(), [1.0, 5.0, 50.0])
    assert fused == [0.5, 0.5, 0.5]


def test_an_event_is_never_ranked_against_itself() -> None:
    eng = _engine()
    eng.score_batch(_snaps([10.0]))
    assert sum(len(buf) for buf in eng._refs.values()) == len(WEIGHTS)  # published after ranking


def test_replay_scores_order_the_stream_so_the_budget_selects_real_fraud() -> None:
    """The replay is what produces the README's precision-at-budget headline."""
    rng = np.random.default_rng(5)
    amounts = list(rng.lognormal(3.0, 0.4, 200))
    fraud = [60, 95, 120, 150, 172, 199]  # after warm-up: these are the outliers
    for i in fraud:
        amounts[i] = 9_000.0
    events = [
        (
            Transaction(txn_id=f"e{i}", ts=T0 + i * 30.0, amount=a, card_id=f"c{i % 9}", merchant_id="m"),
            int(i in fraud),
        )
        for i, a in enumerate(amounts)
    ]
    res = run_replay(events, _engine(), lag_seconds=1.0)
    legit = [i for i in range(200) if i not in fraud]
    assert np.unique(res.scores).size > 100, "replay scores are effectively constant"
    assert res.scores[fraud].min() > res.scores[legit].max()

    point = pr_at_alert_budget(res.scores, res.labels, 0.02)
    assert point.precision > 0.9, f"the budget picked the wrong events: {point}"


def test_budget_goes_to_the_riskiest_events_not_the_first_arrivals() -> None:
    class _Budget:
        def __init__(self, tokens: int) -> None:
            self.tokens = tokens

        def observe(self, n: int = 1, now: float | None = None) -> None:
            pass

        def try_alert(self, now: float, burst: float = 1.0) -> bool:
            self.tokens -= 1
            return self.tokens >= 0

    class _Sink:
        def __init__(self) -> None:
            self.alerts: list[str] = []

        def publish(self, alert) -> None:
            self.alerts.append(alert.txn_id)

    s = get_settings()
    client = InMemoryClient()
    # arrival order deliberately interleaved: the two riskiest are not the first two
    for i in [3, 9, 1, 7, 0, 5, 2, 8, 4, 6]:
        rec = ScoreRecord(txn_id=f"t{i}", ts=1_000.0 + i, per_model={"fused": i / 9.0})
        client.send(s.topic_scores, rec.txn_id, rec.to_dict())
    sink = _Sink()
    run_alert_loop(client, _Budget(2), sink, s, max_idle_polls=1)
    assert set(sink.alerts) == {"t9", "t8"}, f"budget spent on {sink.alerts}"


def test_batch_fusion_contract_is_unchanged_without_a_reference() -> None:
    """The behaviour the existing fusion test pins must survive."""
    np.testing.assert_allclose(fuse({"a": np.array([0.9, 0.1])}, {"a": 1.0}), [2 / 3, 1 / 3])
