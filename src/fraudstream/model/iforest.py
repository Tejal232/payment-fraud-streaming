"""Isolation Forest detector (Liu et al., ICML 2008) — unsupervised member.

Why in the ensemble: trains on unlabeled feature snapshots, so label latency
cannot starve it; excellent at morphological outliers (amount z, velocity).
"""
from __future__ import annotations

import numpy as np


class IsolationForestDetector:
    name = "iforest"

    def __init__(self, version: str = "v0", n_estimators: int = 200, contamination: float = 0.01,
                 random_state: int = 42) -> None:
        self.version = version
        self._params = {
            "n_estimators": n_estimators, "contamination": contamination, "random_state": random_state
        }
        self._model = None  # sklearn.isolation_forest.IsolationForest, set by fit()

    def fit(self, x: np.ndarray) -> IsolationForestDetector:
        """Offline warm-up on a reference window (e.g. first train-days)."""
        from sklearn.ensemble import IsolationForest

        self._model = IsolationForest(**self._params).fit(x)
        return self

    def score(self, x: np.ndarray) -> np.ndarray:
        """Map decision_function (lower = odder) monotonically into [0, 1].

        Uses the empirical CDF of training scores; until fit() is called the
        detector degrades to zeros rather than raising (scorer tolerates
        missing members), which the registry marks version "untrained".
        """
        if self._model is None:
            return np.zeros(len(x))
        raw = -self._model.decision_function(x)
        return _rank_normalize(raw)

    def update(self, x: np.ndarray, y: np.ndarray) -> None:
        """No-op: Isolation Forest has no online update; periodic offline
        refit on the rolling window handles drift (registry swaps versions).
        """
        return None


def _rank_normalize(raw: np.ndarray) -> np.ndarray:
    """Percentile-rank scores in [0, 1]; stable for fusion across models."""
    order = np.argsort(np.argsort(raw))
    return (order + 1) / (len(raw) + 1) if len(raw) else np.asarray(raw, dtype=float)
