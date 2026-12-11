"""Alert budget must cap the realized alert rate near its configured target."""
from __future__ import annotations

from fraudstream.alerts.budget import AlertBudgetController


def test_alert_rate_never_exceeds_budget_over_steady_stream() -> None:
    # rate=1%, 1000 events across one hour; every event scores max risk
    ctl = AlertBudgetController(rate=0.01, floor_per_hour=0.0, window_seconds=3600.0)
    alerts = 0
    for i in range(1000):
        now = 1_000_000.0 + i * 3.6  # 1000 events spread over exactly 1h
        ctl.observe(1)
        if ctl.try_alert(now):
            alerts += 1
    assert alerts <= 1.5 * 0.01 * 1000  # <= 15 of 1000, budget plus refill burst


def test_floor_allows_minimum_review_throughput_when_volume_is_tiny() -> None:
    ctl = AlertBudgetController(rate=0.005, floor_per_hour=6.0, window_seconds=3600.0)
    fired = sum(ctl.try_alert(1_000_000.0 + i * 60.0) for i in range(60))
    assert fired >= 5  # 6/hour floor must survive near-zero volume


def test_bursty_traffic_cannot_exhaust_next_hours_budget() -> None:
    ctl = AlertBudgetController(rate=0.01, floor_per_hour=0.0, window_seconds=3600.0)
    ctl.observe(10_000)
    burst = sum(ctl.try_alert(1_000_000.0) for _ in range(1000))
    later = sum(ctl.try_alert(1_000_000.0 + 1800.0 + i * 3.6) for i in range(2500))
    assert burst <= 100  # capped by tokens, not by observed volume at once
    assert later >= 1    # refill continues; hour-2 capacity not starved
