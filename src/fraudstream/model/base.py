"""Detector interface every model in the ensemble must satisfy.

Scores, not probabilities: the fusion layer is rank-based, so each model only
needs to produce a monotonically meaningful per-event anomaly/risk score in
[0, 1] (higher = riskier). Optional update() enables online learning from
matured delayed labels; unsupervised members may implement it as retrain-no-op.
"""
from __future__ import annotations

from typing import Protocol

import numpy as np


class Detector(Protocol):
    name: str
    version: str

    def score(self, x: np.ndarray) -> np.ndarray:
        """Map (n, d) feature matrix -> (n,) risk scores in [0, 1].

        MUST be safe at serving latency: no refit, no I/O, vectorized.
        """
        ...

    def update(self, x: np.ndarray, y: np.ndarray) -> None:
        """Consume matured labels for incremental learning. y in {0,1}.

        Contract: update() may only be called with labels whose label_ts <=
        current replay/event time (backtest.enforce_maturity guards this).
        """
        ...
