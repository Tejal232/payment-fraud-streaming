"""Point-in-time keyed feature state.

The one hard correctness rule of this whole project lives here: a snapshot for
event at time `ts` must never include information from events after `ts`.
Implemented with bucketed counters keyed by entity; the same object serves the
live consumer (backed by Redis or memory) and the in-process backtest replay.

Bucket layout per (key, window): a dict {bucket_start: (count, sum, sumsq)}.
Eviction drops buckets older than window_width. Redis backend stores one hash
per key (`hset` bucket -> "count,sum,sumsq") with a TTL; wire format below is
already compatible, RedisJsonStore is sketched for Week 2.
"""
from __future__ import annotations

from collections.abc import Iterable
from typing import Protocol

from fraudstream.features.transforms import WindowAgg, build_features
from fraudstream.stream.records import FeatureSnapshot, Transaction

_WINDOWS = {"1min": 60.0, "1h": 3600.0, "24h": 86_400.0}


class KeyedState(Protocol):
    def bump(self, key: str, bucket: float, amount: float) -> None: ...
    def windows(self, key: str, ts: float, now: float) -> dict[str, WindowAgg]: ...
    def distinct(self, key: str, value: str, ts: float, now: float) -> int: ...
    def prune(self, key: str, ts: float) -> None: ...


class InMemoryState:
    """Working bucketed store for tests and single-machine replay."""

    def __init__(self, max_age: float = 7 * 86_400.0) -> None:
        self._max_age = max_age
        self._counts: dict[str, dict[float, tuple[float, float, float]]] = {}
        self._cats: dict[str, dict[str, float]] = {}  # key -> {value: last_ts}

    def bump(self, key: str, bucket: float, amount: float) -> None:
        b = self._counts.setdefault(key, {})
        c, s, q = b.get(bucket, (0.0, 0.0, 0.0))
        b[bucket] = (c + 1.0, s + amount, q + amount * amount)

    def windows(self, key: str, ts: float, now: float) -> dict[str, WindowAgg]:
        buckets = self._counts.get(key, {})
        out: dict[str, WindowAgg] = {}
        for name, width in _WINDOWS.items():
            c = s = q = 0.0
            for b, (bc, bs, bq) in buckets.items():
                if ts - width <= b <= ts:
                    c += bc
                    s += bs
                    q += bq
            out[name] = WindowAgg(c, s, q)
        return out

    def distinct(self, key: str, value: str, ts: float, now: float) -> int:
        """Count distinct values seen for key within 24h of ts (inclusive)."""
        seen = self._cats.setdefault(key, {})
        return sum(1 for v, t in seen.items() if v != value and ts - _WINDOWS["24h"] <= t <= ts) + 1

    def record_category(self, key: str, value: str, ts: float) -> None:
        self._cats.setdefault(key, {})[value] = ts

    def prune(self, key: str, ts: float) -> None:
        cutoff = ts - self._max_age
        if key in self._counts:
            self._counts[key] = {b: v for b, v in self._counts[key].items() if b >= cutoff}


class RedisState:
    """Redis-backed twin of InMemoryState. Implement in Week 2.

    Layout: hash `fs:{key}` field=bucket value="count,sum,sumsq"; hash
    `fc:{key}` field=value last-seen ts; TTL = max_age. Pipeline bump+prune
    per record; ~1-2 ms p99 locally (TARGET). Semantics must match
    InMemoryState exactly — parity is asserted by the same tests via fixture.
    """

    def __init__(self, url: str, max_age: float = 7 * 86_400.0) -> None:  # pragma: no cover
        import redis

        self._r = redis.Redis.from_url(url)
        self._max_age = max_age

    def bump(self, key: str, bucket: float, amount: float) -> None:  # pragma: no cover
        field = str(bucket)
        raw = self._r.hget(f"fs:{key}", field)
        c, s, q = (0.0, 0.0, 0.0) if raw is None else map(float, raw.decode().split(","))
        self._r.hset(f"fs:{key}", field, f"{c + 1},{s + amount},{q + amount * amount}")
        self._r.expire(f"fs:{key}", int(self._max_age))

    def windows(self, key: str, ts: float, now: float) -> dict[str, WindowAgg]:  # pragma: no cover
        raise NotImplementedError("Week 2: HGETALL + bucket-range filter, same math as InMemoryState")

    def distinct(self, key: str, value: str, ts: float, now: float) -> int:  # pragma: no cover
        raise NotImplementedError("Week 2: replace with HLL once cardinality justifies it")

    def record_category(self, key: str, value: str, ts: float) -> None:  # pragma: no cover
        self._r.hset(f"fc:{key}", value, ts)
        self._r.expire(f"fc:{key}", int(_WINDOWS["24h"]) + 60)

    def prune(self, key: str, ts: float) -> None:  # pragma: no cover
        return None  # Redis TTL handles eviction


class PointInTimeFeatureStore:
    """Folds a txn into state and returns its snapshot. Shared by live + replay."""

    def __init__(self, state: KeyedState | None = None, bucket_seconds: float = 60.0) -> None:
        self._state: KeyedState = state if state is not None else InMemoryState()
        self._bucket = bucket_seconds

    def snapshot(self, txn: Transaction, now: float | None = None) -> FeatureSnapshot:
        """Features from events with ts <= txn.ts ONLY (then fold txn in).

        Order matters: read windows BEFORE bumping, so cnt_* excludes the
        current txn (matches how training data and live scoring were defined).
        """
        now = txn.ts if now is None else max(now, txn.ts)
        b = txn.ts - (txn.ts % self._bucket)
        aggs = self._state.windows(f"card:{txn.card_id}", txn.ts, now)
        countries = self._state.distinct(f"card:{txn.card_id}:country", txn.country, txn.ts, now)
        feats = build_features(
            txn,
            aggs["1min"],
            aggs["1h"],
            aggs["24h"],
            countries,
        )
        # fold current event after reading (it is "known" for future events)
        self._state.bump(f"card:{txn.card_id}", b, txn.amount)
        self._state.record_category(f"card:{txn.card_id}:country", txn.country, txn.ts)
        self._state.prune(f"card:{txn.card_id}", txn.ts)
        return FeatureSnapshot(txn_id=txn.txn_id, ts=txn.ts, features=feats, raw=txn.to_dict())


def snapshot_many(store: PointInTimeFeatureStore, txns: Iterable[Transaction]) -> list[FeatureSnapshot]:
    """Convenience for replay: events must arrive sorted by ts (asserted)."""
    prev = 0.0
    out = []
    for txn in txns:
        assert txn.ts >= prev, f"replay requires event-time order, got {txn.ts} after {prev}"
        prev = txn.ts
        out.append(store.snapshot(txn))
    return out
