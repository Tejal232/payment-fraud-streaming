"""Rank-based score fusion.

Rank-normalize each member's scores before weighting so members with different
calibrations (sigmoid probability vs percentile error) combine sanely. Working
implementation; weight tuning happens on the backtest cost loss, not by hand
(docs/evaluation-plan.md).

Ranks only exist when there is a distribution to rank against, so the engine hands
each member's recent score history to :func:`rank_norm`. Without it a one-event
batch -- the shape of the prequential replay, and of any trickle poll -- puts every
transaction at rank 1 of 1 and fuses the whole stream to a constant.
"""
from __future__ import annotations

import numpy as np

#: Scores a member must have emitted before its history can calibrate anything.
REFERENCE_WARMUP = 32


def rank_norm(scores: np.ndarray, reference: np.ndarray | None = None) -> np.ndarray:
    """Place each score in [0, 1] on a scale that does not depend on its batch.

    Ranking the batch is what lets a sigmoid probability and a reconstruction error
    average together, and it has a sharp edge: one value is always rank 1 of 1, so a
    single-event batch fuses to exactly 0.5 whichever transaction it is. The
    prequential replay scores one snapshot per call, so its whole score vector was a
    constant -- ``pr_at_alert_budget`` then broke its ties by arrival order and
    reported the base rate as precision.

    Against a ``reference`` history the position is the score's standardised distance
    from the median, squashed by an algebraic sigmoid: strictly increasing in the raw
    value, so a $9,000 charge outscores a $90 one no matter which batch each landed in
    or how far apart they arrived. An empirical CDF would not do that -- it saturates
    in the extreme tail, exactly where the alert budget selects.
    """
    s = np.asarray(scores, dtype=float)
    if s.size == 0:
        return s
    ref = np.zeros(0, dtype=float) if reference is None else np.sort(np.asarray(reference, dtype=float))
    if ref.size >= REFERENCE_WARMUP:
        median = ref[ref.size // 2]
        interquartile = ref[int(0.75 * (ref.size - 1))] - ref[int(0.25 * (ref.size - 1))]
        scale = interquartile if interquartile > 0 else max(abs(median), 1.0)
        u = (s - median) / (0.25 * scale)
        return 0.5 + 0.5 * u / (1.0 + np.abs(u))
    order = np.empty_like(s)
    order[np.argsort(s, kind="stable")] = np.arange(len(s))
    return (order + 1) / (len(s) + 1.0)


def fuse(
    per_model: dict[str, np.ndarray],
    weights: dict[str, float],
    references: dict[str, np.ndarray] | None = None,
) -> np.ndarray:
    """Weighted average of per-model rank scores, in [0, 1].

    Members absent from `per_model` are skipped (a missing untrained model
    must not pull every score down); weights renormalize over present keys.
    `references`, when supplied, is each member's history of raw scores to rank
    against instead of the current batch.
    """
    keys = [k for k in per_model if k in weights and len(per_model[k])]
    if not keys:
        return np.zeros(len(next(iter(per_model.values()), np.asarray([]))))
    total = sum(weights[k] for k in keys)
    out = np.zeros(len(per_model[keys[0]]))
    for k in keys:
        ref = None if references is None else references.get(k)
        out += (weights[k] / total) * rank_norm(per_model[k], ref)
    return out
