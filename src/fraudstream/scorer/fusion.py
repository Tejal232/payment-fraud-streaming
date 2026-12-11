"""Rank-based score fusion.

Rank-normalize each member's batch scores before weighting so members with
different calibrations (sigmoid probability vs percentile error) combine
sanely. Working implementation; weight tuning happens on the backtest cost
loss, not by hand (docs/evaluation-plan.md).
"""
from __future__ import annotations

import numpy as np


def rank_norm(scores: np.ndarray) -> np.ndarray:
    s = np.asarray(scores, dtype=float)
    if s.size == 0:
        return s
    order = np.empty_like(s)
    order[np.argsort(s, kind="stable")] = np.arange(len(s))
    return (order + 1) / (len(s) + 1.0)


def fuse(per_model: dict[str, np.ndarray], weights: dict[str, float]) -> np.ndarray:
    """Weighted average of per-model rank scores, in [0, 1].

    Members absent from `per_model` are skipped (a missing untrained model
    must not pull every score down); weights renormalize over present keys.
    """
    keys = [k for k in per_model if k in weights and len(per_model[k])]
    if not keys:
        return np.zeros(len(next(iter(per_model.values()), np.asarray([]))))
    total = sum(weights[k] for k in keys)
    out = np.zeros(len(per_model[keys[0]]))
    for k in keys:
        out += (weights[k] / total) * rank_norm(per_model[k])
    return out
