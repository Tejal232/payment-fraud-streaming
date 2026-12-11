"""Environment-driven settings. Deliberately stdlib-only so tests never import
heavy deps just to construct a config object. Values mirror .env.example.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


def _f(name: str, default: float) -> float:
    return float(os.getenv(name, str(default)))


def _s(name: str, default: str) -> str:
    return os.getenv(name, default)


@dataclass(frozen=True)
class Settings:
    """Runtime configuration for every process in the topology."""

    # Streaming
    kafka_brokers: str = field(default_factory=lambda: _s("KAFKA_BROKERS", "localhost:9092"))
    topic_transactions: str = field(default_factory=lambda: _s("TOPIC_TRANSACTIONS", "transactions"))
    topic_features: str = field(default_factory=lambda: _s("TOPIC_FEATURES", "features"))
    topic_scores: str = field(default_factory=lambda: _s("TOPIC_SCORES", "scores"))
    topic_alerts: str = field(default_factory=lambda: _s("TOPIC_ALERTS", "alerts"))
    topic_labels: str = field(default_factory=lambda: _s("TOPIC_LABELS", "labels"))

    # Feature state
    redis_url: str = field(default_factory=lambda: _s("REDIS_URL", "redis://localhost:6379/0"))
    feature_state: str = field(default_factory=lambda: _s("FEATURE_STATE", "inmemory"))
    window_seconds: float = field(default_factory=lambda: _f("WINDOW_SECONDS", 86_400.0))
    bucket_seconds: float = field(default_factory=lambda: _f("BUCKET_SECONDS", 60.0))

    # Scoring / alerting
    model_dir: Path = field(default_factory=lambda: Path(_s("MODEL_DIR", "artifacts/models")))
    alert_budget_rate: float = field(default_factory=lambda: _f("ALERT_BUDGET_RATE", 0.005))
    alert_budget_floor_per_hour: float = field(default_factory=lambda: _f("ALERT_BUDGET_FLOOR_PER_HOUR", 5.0))
    fusion_weights: dict[str, float] = field(
        default_factory=lambda: {
            pair.split(":")[0]: float(pair.split(":")[1])
            for pair in _s("FUSION_WEIGHTS", "iforest:0.25,ae:0.25,mlp:0.5").split(",")
        }
    )

    # Backtest
    data_dir: Path = field(default_factory=lambda: Path(_s("DATA_DIR", "artifacts/data")))
    label_lag_median_days: float = field(default_factory=lambda: _f("LABEL_LAG_MEDIAN_DAYS", 4.0))
    label_lag_max_days: float = field(default_factory=lambda: _f("LABEL_LAG_MAX_DAYS", 14.0))
    maturity_window_days: float = field(default_factory=lambda: _f("MATURITY_WINDOW_DAYS", 14.0))
    cost_fraud_missed_usd: float = field(default_factory=lambda: _f("COST_FRAUD_MISSED_USD", 120.0))
    cost_alert_usd: float = field(default_factory=lambda: _f("COST_ALERT_USD", 8.0))
    random_seed: int = int(_s("RANDOM_SEED", "42"))

    # API
    api_port: int = int(_s("API_PORT", "8000"))


def get_settings() -> Settings:
    """Read .env if present, then the environment; construct Settings."""
    try:  # dotenv is a runtime dep but keep config importable without it
        from dotenv import load_dotenv

        load_dotenv()
    except ImportError:  # pragma: no cover
        pass
    return Settings()
