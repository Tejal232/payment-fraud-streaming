"""Deterministic guardrail rules layered on top of model scores.

Rules exist for three reasons: (1) hard limits ops demands regardless of model
confidence, (2) auditable override paths for error analysis (alerts record
`reason`), (3) coverage during model outages (registry pinned to untrained
versions). Working implementation; thresholds are CONFIG ASSUMPTIONS to tune
against the alert budget, not defaults to trust.
"""
from __future__ import annotations

from dataclasses import dataclass

from fraudstream.stream.records import FeatureSnapshot


@dataclass(frozen=True)
class RuleConfig:
    max_amount_block: float = 10_000.0     # USD; single-transaction ceiling
    country_switch_review: float = 2.0     # >=3 distinct countries in 24h
    burst_cnt_1min_review: float = 8.0     # card-testing velocity guard
    night_high_amount_review: float = 1500.0


def apply_rules(snap: FeatureSnapshot, cfg: RuleConfig = RuleConfig()) -> str | None:
    """Return the first triggered rule name, or None. Cheap + pure -> tested."""
    f = snap.features
    if f.get("amount", 0.0) >= cfg.max_amount_block:
        return "amount_ceiling"
    if f.get("country_switch_24h", 0.0) >= cfg.country_switch_review:
        return "geo_switch"
    if f.get("cnt_1min", 0.0) >= cfg.burst_cnt_1min_review:
        return "velocity_burst"
    if f.get("night_flag", 0.0) == 1.0 and f.get("amount", 0.0) >= cfg.night_high_amount_review:
        return "night_high_amount"
    return None


def decide(score: float, rule: str | None, model_score: float | None,
           budget_allowed: bool) -> tuple[str, str]:
    """Map (fused score, rule hit, budget state) -> (action, reason).

    action: block | review | release. Blocked is reserved for amount ceiling +
    high model score; everything above budget degrades to review queue.
    """
    if rule == "amount_ceiling" and model_score is not None and model_score > 0.9:
        return "block", rule
    if budget_allowed and (rule is not None or score >= 0.5):
        return "review", rule or "model"
    if rule is not None:  # over budget: queue, never page
        return "queue", f"{rule}_over_budget"
    return "release", ""
