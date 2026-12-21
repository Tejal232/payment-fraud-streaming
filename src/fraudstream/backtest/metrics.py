"""Evaluation metrics under imbalance, label latency, and alert budgets.

All pure numpy — the whole protocol guarantee lives here and is unit-tested;
nothing else in backtest/ needs a GPU or a broker.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class BudgetPoint:
    precision: float
    recall: float
    threshold: float
    n_alerted: int
    n_evaluable: int
    masked_fraction: float


def maturity_mask(event_ts: np.ndarray, label_lag: np.ndarray,
                  eval_end: float, maturity_window: float = 0.0) -> np.ndarray:
    """bool mask: event is evaluable iff its label landed by (eval_end - margin).

    The trap this prevents: counting an event with a still-pending label as a
    true negative inflates precision and hides recall loss.
    """
    return (np.asarray(event_ts, float) + np.asarray(label_lag, float)) <= (eval_end - maturity_window)


def pr_at_alert_budget(scores: np.ndarray, labels: np.ndarray, budget: float,
                       mask: np.ndarray | None = None) -> BudgetPoint:
    """Precision/recall at a FIXED alert rate over evaluable events.

    Threshold is chosen so exactly ceil(budget*n) events alert (ties broken by
    score order). This mirrors the production token bucket, unlike a static
    cutoff. Accuracy is never computed: at this prevalence it is a vanity
    number (see README, Models section).
    """
    s = np.asarray(scores, dtype=float)
    y = np.asarray(labels, dtype=int)
    m = np.ones(len(s), dtype=bool) if mask is None else np.asarray(mask, dtype=bool)
    s, y = s[m], y[m]
    n = len(s)
    n_alert = int(max(np.ceil(budget * n), 1)) if n else 0
    if n == 0 or y.sum() == 0:
        return BudgetPoint(0.0, 0.0, float("inf"), 0, n, 1.0 - m.mean() if len(m) else 0.0)
    order = np.argsort(-s, kind="stable")
    alerted = np.zeros(n, dtype=bool)
    alerted[order[:n_alert]] = True
    tp = float((alerted & (y == 1)).sum())
    precision = tp / max(alerted.sum(), 1)
    recall = tp / float(y.sum())
    threshold = float(s[order[n_alert - 1]])
    return BudgetPoint(precision, recall, threshold, int(alerted.sum()), n, 1.0 - m.mean())


def cost_weighted_loss(scores: np.ndarray, labels: np.ndarray, budget: float,
                       cost_fraud_missed: float, cost_alert: float) -> float:
    """USD per evaluable event at the budget operating point.

    FN (fraud not alerted) costs cost_fraud_missed; every alert costs
    cost_alert (review minutes); correct releases cost 0. Unit prices are
    documented ASSUMPTIONS — sweep them in the error-analysis pass.
    """
    s, y = np.asarray(scores, float), np.asarray(labels, int)
    n = len(s)
    order = np.argsort(-s, kind="stable")
    alerted = np.zeros(n, dtype=bool)
    alerted[order[: max(int(np.ceil(budget * n)), 1)]] = True
    fn = float(((y == 1) & ~alerted).sum())
    return (fn * cost_fraud_missed + float(alerted.sum()) * cost_alert) / max(n, 1)


def time_based_split(df, train_frac: float = 0.7, tune_frac: float = 0.15):
    """Split a time-ordered dataframe by event time. No shuffle, no overlap.

    Returns (train, tune, eval) index slices; raises if input is unsorted —
    sorting upstream is part of the protocol, not this function's job.
    """
    ts = np.asarray(df["ts"], dtype=float)
    if not (np.diff(ts) >= 0).all():
        raise ValueError("time_based_split requires event-time-sorted rows")
    i1 = int(train_frac * len(ts))
    i2 = int((train_frac + tune_frac) * len(ts))
    return df.iloc[:i1], df.iloc[i1:i2], df.iloc[i2:]


def psi(a: Sequence[float], b: Sequence[float], bins: int = 20) -> float:
    """Population Stability Index between train and live distributions.

    Drift monitor: TARGET alert at PSI > 0.2 (evaluation-plan.md).
    """
    a_, b_ = np.asarray(a, float), np.asarray(b, float)
    edges = np.unique(np.quantile(a_, np.linspace(0, 1, bins + 1)))
    ha, _ = np.histogram(a_, bins=edges)
    hb, _ = np.histogram(b_, bins=edges)
    pa = np.clip(ha / ha.sum(), 1e-6, None)
    pb = np.clip(hb / hb.sum(), 1e-6, None)
    return float(np.sum((pb - pa) * np.log(pb / pa)))
