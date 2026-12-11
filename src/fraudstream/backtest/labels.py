"""Delayed-label simulation: the heart of the evaluation trap, made explicit.

In production a scored transaction is UNKNOWABLE at score time; its truth
arrives via chargeback 3-14 days later. The simulator turns a labeled corpus
into that regime: ground truth stays hidden until its lag elapses, at which
point a DelayedLabel record "lands" on the labels topic.

Distribution choice: lognormal lag (median label_lag_median_days, hard cap
label_lag_max_days) approximates real chargeback timing — most notice files
arrive within days, a long tail lands near the 30-day issuer deadline.
Analyst verdicts (fast) are modeled as a second stream: only alerted items
get them, with an injected error rate — this asymmetry (we only learn labels
for what we chose to review) is itself a selection-bias trap worth writing up
in the Week-5 report.
"""
from __future__ import annotations

import math
import random

from fraudstream.stream.records import DelayedLabel


class LabelDelaySimulator:
    def __init__(self, median_days: float = 4.0, max_days: float = 14.0,
                 analyst_share: float = 0.4, analyst_error_rate: float = 0.05,
                 seed: int = 42) -> None:
        self._sigma = math.sqrt(2.0 * math.log(2.0 * max(median_days, 0.1)))  # ln(median)=mu
        self._median = median_days
        self._max = max_days
        self._analyst_share = analyst_share
        self._err = analyst_error_rate
        self._rng = random.Random(seed)

    def sample_lag_days(self) -> float:
        """Lognormal lag truncated at max_days."""
        lag = self._rng.lognormvariate(math.log(self._median), self._sigma)
        return min(max(lag, 0.05), self._max)

    def make_labels(self, txn_ts_by_id: dict[str, float],
                    truth: dict[str, int]) -> list[DelayedLabel]:
        """Full corpus -> label stream (sorted by landing time).

        Negative (legit) transactions mostly never receive an explicit label —
        silence is the norm; only a sampled subset gets analyst confirmation.
        Fraud positives always eventually get a chargeback label.
        """
        out: list[DelayedLabel] = []
        for txn_id, is_fraud in truth.items():
            ts = txn_ts_by_id[txn_id]
            roll = self._rng.random()
            if is_fraud:
                source = "analyst" if roll < self._analyst_share else "chargeback"
                lag_days = self._median * 0.05 if source == "analyst" else self.sample_lag_days()
                label = 0 if (source == "analyst" and self._rng.random() < self._err) else 1
            elif roll < 0.01:  # 1% of legit get analyst confirmation -> label 0
                lag_days = self._median * 0.05
                label = 0
                source = "analyst"
            else:
                continue
            out.append(DelayedLabel(txn_id=txn_id, txn_ts=ts,
                                    label_ts=ts + lag_days * 86_400.0,
                                    label=label, source=source))
        out.sort(key=lambda d: d.label_ts)
        return out
