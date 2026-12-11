"""Record schemas shared by producer, stream processors and tests.

These are the wire format for every topic (JSON dicts). Keep them frozen-ish:
schema_version gates consumer behavior when fields change.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

SCHEMA_VERSION = 1


@dataclass
class Transaction:
    """One raw authorization event. ts is EVENT time (epoch seconds)."""

    txn_id: str
    ts: float
    amount: float
    card_id: str
    merchant_id: str
    category: str = "unknown"
    country: str = "US"
    device_id: str = ""
    email_domain: str = ""
    card_present: bool = True
    schema_version: int = SCHEMA_VERSION

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Transaction":
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


@dataclass
class FeatureSnapshot:
    """Point-in-time features for a txn, emitted on the features topic.

    `features` must contain ONLY information available at `ts`: the raw txn
    itself plus windowed aggregates over strictly-older events. This record is
    what the backtest replays, so online/offline parity lives or dies here.
    """

    txn_id: str
    ts: float
    features: dict[str, float]
    raw: dict[str, Any]
    late: bool = False
    schema_version: int = SCHEMA_VERSION

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "FeatureSnapshot":
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


@dataclass
class ScoreRecord:
    txn_id: str
    ts: float
    per_model: dict[str, float]  # {"iforest": .., "ae": .., "mlp": .., "fused": ..}
    model_versions: dict[str, str] = field(default_factory=dict)
    latency_ms: float = -1.0
    schema_version: int = SCHEMA_VERSION

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "ScoreRecord":
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


@dataclass
class AlertRecord:
    txn_id: str
    ts: float
    score: float
    reason: str            # "model" | rule name, for FP error analysis
    action: str = "review"  # block | review | release
    schema_version: int = SCHEMA_VERSION

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "AlertRecord":
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


@dataclass
class DelayedLabel:
    """Label that lands label_ts seconds after the transaction's ts.

    The gap (label_ts - ts) is what makes naive evaluation wrong; see
    docs/evaluation-plan.md. source distinguishes authoritative chargebacks
    from noisy analyst verdicts.
    """

    txn_id: str
    txn_ts: float
    label_ts: float
    label: int  # 0 | 1
    source: str = "chargeback"
    schema_version: int = SCHEMA_VERSION

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "DelayedLabel":
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})
