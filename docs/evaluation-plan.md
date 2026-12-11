# Evaluation Plan

Every number in this repo is a TARGET or an assumption until the Week-5 backtest report exists. This document defines the protocols `backtest/` implements and the report it must produce.

## The evaluation trap, stated precisely

Fraud labels arrive days after scoring. If evaluation assigns "no label yet" the meaning "not fraud," a model is rewarded for missing every transaction scored inside the label-lag window; conversely, a random train/test split lets a model trained on day-10 chargebacks score day-3 traffic it has already effectively seen the truth of. Both failure modes inflate measured precision and hide real-world misses. Countermeasures, in order of importance:

1. **Time-based splits only.** Train window < tune window < eval window in event time; no shuffle anywhere across the boundary.
2. **Label-maturity mask.** At eval cutoff T, an event at t is evaluable only if t + lag_max <= T (or its actual label landed). Non-mature events are *excluded*, never imputed as negatives. Report the excluded fraction; a backtest excluding >20% of events is too immature to believe.
3. **Prequential (test-then-train) replay.** For each event: score, log, then apply any newly matured labels for an incremental update. Mirrors the live system chronologically, so metric movement over replay windows approximates metric movement in production.

## Metrics

- **Precision / Recall at fixed alert budget B.** B = fraction of transactions allowed to alert (primary TARGET B = 0.5%). Threshold is set from the eval-window score distribution to hit exactly B; report P and R at that operating point. This replaces "accuracy" entirely — at 0.172% positives, trivial accuracy is 99.828% and says nothing.
- **PR-AUC** (average precision) on the maturity-masked eval window; also **recall at precision = 0.30** as an ops-plausible point.
- **Cost-weighted loss.** Per-event: FN = $120 (assumed chargeback + fees + penalty), alert = $8 (assumed review minute cost), FP-without-block counted at review cost. Total cost / eval events; compare models at matched budget and free-running. Unit costs are ASSUMPTIONS, configurable in `backtest/metrics.py`.
- **Latency:** end-to-end p50/p99 per window; score-service CPU per 1k events (cost proxy).
- **Budget compliance:** |alerts/B - 1| per hour; this is a metric because a drifting static threshold quietly breaks analyst capacity.

## Baselines to beat (all under identical protocol)

1. Random alerting (floor).
2. Amount-percentile rule (alert top 0.5% amount).
3. Logistic regression on point-in-time features, weekly refit.
4. Each member model alone (IF, AE, MLP), then the fused ensemble.

## Error analysis checklist (run on every backtest)

- FN buckets: by model source (did any member rank it top 5%?), amount decile, velocity decile, hour-of-day. FN found by AE but not MLP = label-latency blind spot; FN found by neither = feature gap.
- FP buckets: rule vs model origin; FP rate by merchant category; top-20 repeated FP cards (possible mislabels).
- Drift: PSI per feature between train and eval windows (TARGET alert at PSI > 0.2); score-histogram shift.
- Sensitivity: sweep B in {0.1%, 0.5%, 1%} and recompute; report the P-R-budget curve, not one point.

## Success targets (TARGETS, not results)

| Metric | Baseline expectation | Target |
|---|---|---|
| Precision @ B=0.5% (ULB replay) | ~0.2–0.4 (GBDT literature range) | >= 0.60 |
| Recall @ B=0.5% | — | >= 0.45 |
| PR-AUC vs logistic | ~2x | >= 0.30 |
| Cost loss vs logistic | — | >= 25% reduction |
| p99 score latency | — | < 50 ms local |
| Budget compliance | — | within 10% |

## Statistical honesty rules

- Report positives evaluated (n_fraud in mask); a precision figure on ~50 labeled frauds gets a Wilson interval, always.
- One seed, one corpus is one data point: cross-check ranking of models on IEEE-CIS before claiming the ensemble generalizes.
- The weekly CI job runs the fast metrics on a 20k-event subsample; full-corpus backtests run in Week 5 and are committed as JSON, regenerable with `make replay`.
