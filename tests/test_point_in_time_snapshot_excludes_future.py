"""Feature store must read history strictly at/before the event's ts.

A snapshot for txn at T2 must be identical whether or not a T3 > T2 event was
already ingested. If this test ever fails, online and offline numbers diverge
and every metric in this repo is fiction.
"""
from __future__ import annotations

from fraudstream.features.online import PointInTimeFeatureStore
from fraudstream.stream.records import Transaction


def _txn(tid: str, ts: float, amount: float, card: str = "c1") -> Transaction:
    return Transaction(txn_id=tid, ts=ts, amount=amount, card_id=card, merchant_id="m1")


def test_snapshot_ignores_events_after_event_time() -> None:
    from fraudstream.features.online import InMemoryState

    # store B pre-ingests a FUTURE event (ts 5000); its snapshot of the ts-1000
    # txn must equal store A's snapshot, which never saw the future.
    a = PointInTimeFeatureStore(InMemoryState())
    b = PointInTimeFeatureStore(InMemoryState())
    b.snapshot(_txn("t3", 5000.0, 999.0))
    snap_b = b.snapshot(_txn("t2", 1000.0, 50.0))
    snap_a = a.snapshot(_txn("t2", 1000.0, 50.0))
    assert snap_a.features == snap_b.features


def test_snapshot_counts_prior_events_of_same_card_only() -> None:
    store = PointInTimeFeatureStore()
    store.snapshot(_txn("a", 100.0, 10.0, card="c1"))
    store.snapshot(_txn("b", 200.0, 20.0, card="c2"))
    snap = store.snapshot(_txn("c", 300.0, 30.0, card="c1"))
    assert snap.features["cnt_24h"] == 1.0  # 'a' only; 'b' is another card
    assert snap.features["amount"] == 30.0   # current event never counted
