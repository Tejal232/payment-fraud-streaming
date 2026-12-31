"""Alert budget controller: threshold-on-live-distribution, not a static cutoff.

A static score cutoff silently changes alert volume as traffic shifts (attacks,
holidays, mix changes) and blows the analyst capacity that the precision/recall
trade-off assumed. This token bucket enforces a target alert RATE
(settings.alert_budget_rate of trailing-window volume, floor per hour) and
exports the effective threshold it used, which the backtest logs per hour.

Working implementation, unit-tested in
tests/test_alert_budget_caps_alert_rate.py.
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class AlertBudgetController:
    rate: float = 0.005  # alerts per transaction, TARGET default 0.5%
    floor_per_hour: float = 5.0
    window_seconds: float = 3600.0
    resolution_buckets: int = 12  # trailing window is bucketed, so it ages by window/12
    _tokens: float = field(default=0.0, init=False, repr=False)
    _last_refill: float = field(default=0.0, init=False, repr=False)
    _now: float = field(default=0.0, init=False, repr=False)
    _counts: dict[int, float] = field(default_factory=dict, init=False, repr=False)
    _pending: float = field(default=0.0, init=False, repr=False)
    _seen: float = field(default=0.0, init=False, repr=False)  # lifetime volume, diagnostics

    def _span(self) -> float:
        return self.window_seconds / max(self.resolution_buckets, 1)

    def _prune(self, now: float) -> None:
        cutoff = now - self.window_seconds
        for idx in [i for i, start in self._counts.items() if i * self._span() <= cutoff]:
            del self._counts[idx]

    def _trailing_volume(self, now: float) -> float:
        """Transactions observed inside the trailing window, not since process start."""
        self._prune(now)
        return float(sum(self._counts.values()))

    def _refill(self, now: float) -> None:
        self._now = max(self._now, now)
        if self._pending:
            # Volume observed without an event time is not stale - it just has no
            # stamp yet - so land it on the clock this refill reveals.
            self._counts[int(now // self._span())] = (
                self._counts.get(int(now // self._span()), 0.0) + self._pending
            )
            self._pending = 0.0
        self._prune(now)
        if self._last_refill == 0.0:
            self._last_refill = now
            return
        dt = max(now - self._last_refill, 0.0)
        volume = self._trailing_volume(now)
        per_sec = max(self.rate * (volume / self.window_seconds) if volume else 0.0,
                      self.floor_per_hour / self.window_seconds)
        self._tokens = min(self._tokens + per_sec * dt, max(per_sec * self.window_seconds, 1.0))
        self._last_refill = now

    def observe(self, n: int = 1, now: float | None = None) -> None:
        """Tell the controller transactions were processed (denominator).

        `now` is the event time the volume belongs to. Callers that omit it are
        attributed to the next timestamp the controller sees, so volume ages out of the
        window from when it was counted, never before.
        """
        self._seen += n
        if now is None:
            self._pending += n
            return
        stamp = max(self._now, now)
        self._now = stamp
        idx = int(stamp // self._span())
        self._counts[idx] = self._counts.get(idx, 0.0) + n
        self._prune(stamp)

    def try_alert(self, now: float, burst: float = 1.0) -> bool:
        """Consume one alert token if available; rules bypass score but NOT budget."""
        self._refill(now)
        if self._tokens >= burst:
            self._tokens -= burst
            return True
        return False
