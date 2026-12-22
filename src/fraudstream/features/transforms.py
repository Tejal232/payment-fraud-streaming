"""Pure feature transforms over (txn, history aggregates).

Everything the online store and the batch replay share goes here so a
feature change lands once. Functions must stay side-effect free and depend
only on information at event time `ts` — point-in-time correctness is tested
in tests/test_point_in_time_snapshot_excludes_future.py.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

from fraudstream.stream.records import Transaction


@dataclass(frozen=True)
class WindowAgg:
    """Aggregate of prior events for one key over one window."""

    count: float
    amount_sum: float
    amount_sumsq: float

    @property
    def mean(self) -> float:
        return self.amount_sum / self.count if self.count > 0 else 0.0

    @property
    def std(self) -> float:
        if self.count < 2:
            return 0.0
        var = max(self.amount_sumsq / self.count - self.mean**2, 0.0)
        return math.sqrt(var)


# Feature names emitted in FeatureSnapshot.features; the model layer consumes
# exactly this list (order-stable) to avoid silent column drift.
FEATURE_NAMES: tuple[str, ...] = (
    "amount",
    "amount_log",
    "amount_z_1h",
    "amount_z_24h",
    "cnt_1min",
    "cnt_1h",
    "cnt_24h",
    "amt_mean_24h_ratio",
    "country_switch_24h",
    "card_present",
    "night_flag",
)


def build_features(
    txn: Transaction,
    agg_1min: WindowAgg,
    agg_1h: WindowAgg,
    agg_24h: WindowAgg,
    distinct_countries_24h: int,
) -> dict[str, float]:
    """Compose the model input vector for one txn + its point-in-time state."""
    z1h = (txn.amount - agg_1h.mean) / agg_1h.std if agg_1h.std > 1e-9 else 0.0
    z24h = (txn.amount - agg_24h.mean) / agg_24h.std if agg_24h.std > 1e-9 else 0.0
    hour = (txn.ts // 3600) % 24
    ratio = txn.amount / agg_24h.mean if agg_24h.mean > 0 else math.log1p(txn.amount)
    return {
        "amount": txn.amount,
        "amount_log": math.log1p(txn.amount),
        "amount_z_1h": z1h,
        "amount_z_24h": z24h,
        "cnt_1min": agg_1min.count,
        "cnt_1h": agg_1h.count,
        "cnt_24h": agg_24h.count,
        "amt_mean_24h_ratio": min(ratio, 200.0),  # guard vs divide-by-tiny
        "country_switch_24h": max(distinct_countries_24h - 1, 0),
        "card_present": float(txn.card_present),
        "night_flag": float(hour < 6),
    }


def heuristic_score(features: dict[str, float]) -> float:
    """Unsupervised z-score baseline: also the fallback scorer pre-training.

    Working glue so the API and CI smoke path run without model artifacts.

    This value is published as ``per_model["fused"]``, whose contract is the
    unit interval (``/score`` asserts it and the alert layer thresholds it at
    0.5), so it is clamped at both ends. Spending *less* than a card's own norm
    is merely benign, not anti-fraud evidence, so a negative z saturates at 0
    instead of driving the score negative: a $1 charge on a card that usually
    spends ~$1000 puts ``amount_z_1h`` near -31 and scored -14.9 unclamped.
    """
    z = max(features.get("amount_z_1h", 0.0), features.get("amount_z_24h", 0.0))
    burst = min(features.get("cnt_1min", 0.0) / 10.0, 1.0)
    geo = min(features.get("country_switch_24h", 0.0) / 3.0, 1.0)
    return min(max(0.9 * z / 6.0 + 0.6 * burst + 0.6 * geo, 0.0), 1.0)
