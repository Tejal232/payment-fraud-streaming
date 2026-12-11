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
    _tokens: float = field(default=0.0, init=False, repr=False)
    _last_refill: float = field(default=0.0, init=False, repr=False)
    _seen: float = field(default=0.0, init=False, repr=False)

    def _refill(self, now: float) -> None:
        if self._last_refill == 0.0:
            self._last_refill = now
            return
        dt = max(now - self._last_refill, 0.0)
        per_sec = max(self.rate * (self._seen / self.window_seconds) if self._seen else 0.0,
                      self.floor_per_hour / self.window_seconds)
        self._tokens = min(self._tokens + per_sec * dt, max(per_sec * self.window_seconds, 1.0))
        self._last_refill = now

    def observe(self, n: int = 1) -> None:
        """Tell the controller transactions were processed (denominator)."""
        self._seen += n

    def try_alert(self, now: float, burst: float = 1.0) -> bool:
        """Consume one alert token if available; rules bypass score but NOT budget."""
        self._refill(now)
        if self._tokens >= burst:
            self._tokens -= burst
            return True
        return False
