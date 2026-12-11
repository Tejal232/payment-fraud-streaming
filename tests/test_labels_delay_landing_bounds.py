"""Delayed labels must land strictly after their transaction, within bounds."""
from __future__ import annotations

from fraudstream.backtest.labels import LabelDelaySimulator
from fraudstream.stream.records import Transaction


def test_label_ts_always_after_txn_ts_and_within_cap() -> None:
    sim = LabelDelaySimulator(median_days=4.0, max_days=14.0, seed=7)
    t0 = 1_600_000_000.0
    ts_by_id = {f"t{i}": t0 + i * 100.0 for i in range(500)}
    truth = {tid: int(i % 11 == 0) for i, tid in enumerate(ts_by_id)}
    labels = sim.make_labels(ts_by_id, truth)
    assert labels, "fraud positives must always yield a label"
    for lab in labels:
        assert lab.label_ts > lab.txn_ts
        assert lab.label_ts - lab.txn_ts <= 14.0 * 86_400.0
    fraud_ids = {tid for tid, v in truth.items() if v == 1}
    assert fraud_ids <= {l.txn_id for l in labels}


def test_label_stream_is_sorted_by_landing_time() -> None:
    sim = LabelDelaySimulator(seed=1)
    ts_by_id = {f"t{i}": float(i) * 3600 for i in range(200)}
    truth = {tid: int(i % 5 == 0) for i, tid in enumerate(ts_by_id)}
    labels = sim.make_labels(ts_by_id, truth)
    assert all(a.label_ts <= b.label_ts for a, b in zip(labels, labels[1:]))
