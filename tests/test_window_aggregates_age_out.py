"""Sliding windows: buckets beyond the window width must age out."""
from __future__ import annotations

from fraudstream.features.online import InMemoryState, PointInTimeFeatureStore
from fraudstream.stream.records import Transaction


def test_1h_count_drops_after_events_age_out() -> None:
    store = PointInTimeFeatureStore(InMemoryState())
    base = 1_600_000_000.0
    for i in range(5):
        store.snapshot(Transaction(txn_id=f"a{i}", ts=base + i, amount=10.0,
                                   card_id="c1", merchant_id="m"))
    later = store.snapshot(Transaction(txn_id="b", ts=base + 7200, amount=10.0,
                                       card_id="c1", merchant_id="m"))
    assert later.features["cnt_1h"] == 0.0
    assert later.features["cnt_24h"] == 5.0
    assert later.features["cnt_1min"] == 0.0


def test_prune_bounds_state_memory() -> None:
    state = InMemoryState(max_age=1000.0)
    store = PointInTimeFeatureStore(state)
    base = 1_600_000_000.0
    for i in range(50):
        store.snapshot(Transaction(txn_id=f"a{i}", ts=base + i * 10.0, amount=1.0,
                                   card_id="c1", merchant_id="m"))
    buckets = state._counts["card:c1"]  # noqa: SLF001 - white-box capacity check
    assert max(buckets) - min(buckets) <= 1000.0 + 1e-9
