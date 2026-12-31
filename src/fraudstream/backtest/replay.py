"""Prequential replay harness: the live path, run offline, in event time.

Protocol (docs/evaluation-plan.md): for each event, score FIRST with current
models and current point-in-time features, then apply newly landed delayed
labels, then optionally incrementally update. There is deliberately no second
scoring implementation — this module calls the same PointInTimeFeatureStore,
ScoreEngine and AlertBudgetController as production.

Run:
    python -m fraudstream.backtest.replay --parquet artifacts/synthetic.parquet \
        --out artifacts/report.json --quick
"""
from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from fraudstream.alerts.budget import AlertBudgetController
from fraudstream.backtest.metrics import BudgetPoint, cost_weighted_loss, pr_at_alert_budget
from fraudstream.config import Settings, get_settings
from fraudstream.features.online import PointInTimeFeatureStore
from fraudstream.scorer.engine import ScoreEngine
from fraudstream.stream.records import Transaction


@dataclass
class ReplayResult:
    scores: np.ndarray = field(default_factory=lambda: np.array([]))
    labels: np.ndarray = field(default_factory=lambda: np.array([]))
    ts: np.ndarray = field(default_factory=lambda: np.array([]))
    landed_lag: np.ndarray = field(default_factory=lambda: np.array([]))  # inf = never
    n_updates: int = 0

    def eval_slice(self, eval_start: float, eval_end: float,
                   maturity_window: float = 0.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(scores, labels, mask) for events in [eval_start, eval_end);
        unlanded labels are NaN-labeled then masked out — never zeroed."""
        in_win = (self.ts >= eval_start) & (self.ts < eval_end)
        landed = np.isfinite(self.landed_lag) & (self.ts + self.landed_lag <= eval_end - maturity_window)
        return self.scores[in_win], self.labels[in_win], landed[in_win]

    def budget_point(self, eval_start: float, eval_end: float, budget: float,
                     maturity_window: float = 0.0) -> BudgetPoint:
        s, y, m = self.eval_slice(eval_start, eval_end, maturity_window)
        # Hand the mask to the metric instead of pre-applying it: masked_fraction is
        # derived from that argument, so pre-masking reported "0% excluded" for a
        # window where the maturity mask dropped everything.
        return pr_at_alert_budget(s, y, budget, mask=m)

    def cost_loss(self, eval_start: float, eval_end: float, budget: float,
                  s: Settings) -> float:
        ss, y, m = self.eval_slice(eval_start, eval_end)
        return cost_weighted_loss(ss[m], y[m], budget, s.cost_fraud_missed_usd, s.cost_alert_usd)


def run_replay(events: Sequence[tuple[Transaction, int]],
               engine: ScoreEngine,
               store: PointInTimeFeatureStore | None = None,
               budget: AlertBudgetController | None = None,
               lag_seconds: float = 24 * 3600.0,
               update_every: int = 0) -> ReplayResult:
    """Test-then-train replay over event-time-sorted (txn, ground_truth) rows.

    lag_seconds compresses real label latency into replayable time for corpora
    that span hours (ULB = 2 days); `--full-lag` uses the simulator instead.
    Ground truth is NEVER visible to `engine` until its lag elapses — the
    pending dict is the firewall, covered by
    tests/test_replay_is_prequential_and_label_safe.py.
    """
    for i in range(len(events) - 1):
        assert events[i][0].ts <= events[i + 1][0].ts, "events must be event-time sorted"
    store = store or PointInTimeFeatureStore()
    budget = budget or AlertBudgetController()
    res = ReplayResult()
    pending: list[tuple[float, str, int]] = []  # (land_at, txn_id, label)
    label_at: dict[str, tuple[float, int]] = {}
    idx: dict[str, int] = {}
    for txn, truth in events:
        # --- score first (no label info used) ---
        snap = store.snapshot(txn)
        rec = engine.score_batch([snap])[0]
        # --- release matured labels ---
        still = []
        for land_at, tid, lab in pending:
            (label_at.__setitem__(tid, (txn.ts, lab)) if land_at <= txn.ts else still.append((land_at, tid, lab)))
        pending = still
        # --- record ---
        i = len(res.ts)
        idx[txn.txn_id] = i
        res.ts = np.append(res.ts, txn.ts)
        res.scores = np.append(res.scores, rec.per_model["fused"])
        res.labels = np.append(res.labels, truth)  # ground truth for REPORT only
        lag = np.inf
        pending.append((txn.ts + lag_seconds, txn.txn_id, truth))
        res.landed_lag = np.append(res.landed_lag, lag)
        budget.observe(1, now=txn.ts)
        if rec.per_model["fused"] >= 0.5:
            budget.try_alert(txn.ts)
        if update_every and (i + 1) % update_every == 0:
            res.n_updates += 1  # Week 5: batch matured (txn, label) into engine updates
    # fix landed_lag from label_at after full pass (first landing per event)
    for tid, (land_ts, _lab) in label_at.items():
        if tid in idx:
            res.landed_lag[idx[tid]] = land_ts - res.ts[idx[tid]]
    return res


def main() -> None:  # pragma: no cover - CLI wiring finalized Week 5
    ap = argparse.ArgumentParser(description=__doc__)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--parquet", type=Path)
    src.add_argument("--data-dir", type=Path)
    ap.add_argument("--out", type=Path, default=Path("artifacts/report.json"))
    ap.add_argument("--quick", action="store_true", help="subsample + small budget sweep")
    a = ap.parse_args()
    s = get_settings()
    import pandas as pd

    if a.parquet:
        df = pd.read_parquet(a.parquet)
    else:
        df = pd.concat(pd.read_parquet(p) for p in sorted(a.data_dir.glob("*.parquet")))
    df = df.sort_values("ts").reset_index(drop=True)
    if a.quick:
        df = df.head(20_000)
    events = [
        (Transaction(txn_id=str(r.txn_id), ts=float(r.ts), amount=float(r.amount),
                     card_id=str(r.card_id), merchant_id=str(r.merchant_id),
                     category=str(getattr(r, "category", "online")),
                     country=str(getattr(r, "country", "US")),
                     device_id=str(getattr(r, "device_id", "")),
                     card_present=bool(getattr(r, "card_present", True))),
         int(getattr(r, "is_fraud", 0)))
        for r in df.itertuples()
    ]
    engine = ScoreEngine.from_registry(s)
    res = run_replay(events, engine, lag_seconds=3600.0)
    ts0, ts1 = float(res.ts.min()), float(res.ts.max())
    points = {f"budget_{b:.3f}": res.budget_point(ts0, ts1 + 1, b).__dict__
              for b in ((0.001, 0.005, 0.01) if not a.quick else (0.005,))}
    report = {
        "protocol": "prequential test-then-train, maturity-masked; TARGETS in README",
        "n_events": len(events),
        "fraud_rate": float(np.mean([t for _, t in events])),
        "points": points,
        "cost_loss_per_event_usd": res.cost_loss(ts0, ts1 + 1, 0.005, s),
    }
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
