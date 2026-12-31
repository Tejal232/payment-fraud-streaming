"""The alert budget must be a rate over the *trailing* window, not over lifetime volume.

`_refill` computed per_sec from `self._seen`, an ever-increasing count of every
transaction the process has ever observed, so one Black-Friday-sized burst raised the
alert ceiling permanently: after 500k observed transactions the controller handed out
599 alerts in a subsequent quiet hour against a 5/hour floor, while the same quiet hour
on a baseline day allowed 4. alerts/1000 transactions is the compliance number
docs/evaluation-plan.md gates ("|alerts/B - 1| per hour within 10%") and the reviewer
capacity README.md:15 promises to hold, so a stale spike silently voids both.
"""

from __future__ import annotations

from fraudstream.alerts.budget import AlertBudgetController

T0 = 1_700_000_000.0
HOUR = 3600.0


def _make(rate: float = 0.005, floor: float = 5.0) -> AlertBudgetController:
    return AlertBudgetController(rate=rate, floor_per_hour=floor, window_seconds=HOUR)


def _alerts_in_quiet_hour(ctl: AlertBudgetController, attempts: int = 600) -> int:
    """One hour of low traffic, 6s apart, starting well after the spike aged out."""
    start = T0 + 10 * HOUR
    return sum(ctl.try_alert(start + i * (HOUR / attempts)) for i in range(attempts))


def test_a_spike_that_aged_out_stops_buying_alert_capacity() -> None:
    # Deliberately the call style both shipped callers use (observe, then try_alert at
    # the event time), so this fails on the arithmetic rather than on a missing argument.
    spiked = _make()
    spiked.observe(500_000)
    spiked.try_alert(T0 + 1.0)
    baseline = _make()
    baseline.observe(20)
    baseline.try_alert(T0 + 1.0)

    after_spike, after_baseline = _alerts_in_quiet_hour(spiked), _alerts_in_quiet_hour(baseline)
    # Both hours are floor-bound: the 500k burst is two windows in the past.
    assert after_spike == after_baseline, (
        f"a burst that left the window still raised the ceiling: {after_spike} vs {after_baseline}"
    )
    assert after_spike < 30, f"quiet-hour alerts {after_spike} blew the 5/hour floor contract"


def test_the_budget_still_tracks_volume_inside_the_current_window() -> None:
    """Aging the spike out must not flatten the rate term into the floor."""
    quiet_day = _make()
    busy_day = _make()
    for i in range(50):  # 200/min vs 2000/min, sustained across the hour
        quiet_day.observe(200, now=T0 + i * 72.0)
        busy_day.observe(2000, now=T0 + i * 72.0)

    def drained(ctl: AlertBudgetController) -> int:
        n = 0
        for i in range(4000):
            t = T0 + HOUR - 60.0 + i * 0.01
            ctl.observe(1, now=t)
            n += int(ctl.try_alert(t))
        return n

    quiet, busy = drained(quiet_day), drained(busy_day)
    assert busy > quiet, (quiet, busy)
    # rate 0.5% of ~1000 transactions still inside the window, plus the 5/hour floor.
    assert busy == quiet * 0 or busy >= 2 * quiet, (quiet, busy)


def test_volume_is_attributed_to_its_event_time_not_to_the_read() -> None:
    ctl = _make()
    ctl.observe(100_000, now=T0)
    assert ctl._trailing_volume(T0) == 100_000
    assert ctl._trailing_volume(T0 + HOUR + 1.0) == 0.0


def test_the_window_state_stays_bounded_under_a_long_run() -> None:
    ctl = _make()
    for i in range(20_000):
        ctl.observe(3, now=T0 + i * 1.5)
    assert len(ctl._counts) <= ctl.resolution_buckets + 1, sorted(ctl._counts)[:5]
    # 3 transactions every 1.5s = 2/s, so a 3600s window can hold at most 7200 of them.
    assert ctl._trailing_volume(T0 + 20_000 * 1.5) <= 2.0 * HOUR


def test_undated_volume_lands_on_the_next_clock_the_controller_sees() -> None:
    """Callers that omit now must not have their volume treated as ancient."""
    ctl = _make()
    ctl.observe(10_000)  # no event time available
    ctl.try_alert(T0)  # this is the first time the controller learns a clock
    assert ctl._trailing_volume(T0) == 10_000, ctl._counts
    assert ctl._trailing_volume(T0 + HOUR + 1.0) == 0.0


def test_lifetime_seen_is_kept_only_as_a_diagnostic() -> None:
    ctl = _make()
    ctl.observe(500_000, now=T0)
    ctl.observe(1, now=T0 + 20 * HOUR)
    assert ctl._seen == 500_001
    assert ctl._trailing_volume(T0 + 20 * HOUR) == 1.0
