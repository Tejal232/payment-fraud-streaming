# Payment Fraud Streaming — Real-Time Anomaly Detection Platform

Streaming fraud engine for payment transactions: Redpanda/Kinesis ingestion, point-in-time online features, a fused ensemble scorer (Isolation Forest + autoencoder + supervised MLP) at a TARGET p99 of 50 ms, budget-controlled alerting, and a prequential backtest that replays the live path against labels that arrive up to 14 days late.

## Problem statement, target user, business impact

Payment teams must decide "block, review, or release" on every authorization within milliseconds, while true fraud is rare (0.03–3.4% of events depending on the source), expensive to miss (chargebacks, fees, network penalties), and expensive to over-alert (manual review headcount, customer friction, card-testing false blocks). The confirmed label for a suspicious transaction typically arrives days later via chargeback notice or analyst review, so the model in production today is trained on yesterday's incomplete truth.

Target user: a fraud/risk operations engineer at a payments company (or the solo engineer playing that role end to end). Business impact: every point of recall gained at a fixed alert budget is fraud loss avoided without added reviewer load; every point of precision at fixed recall is reviewer minutes returned. This project makes that trade-off explicit, measurable, and replayable.

## Why this is L4-level

- **Delayed feedback breaks naive evaluation.** Labels mature days after scoring; random splits leak tomorrow's label into today's training. Time-based splits, a label-maturity window, and prequential (test-then-train) replay keep offline metrics describing the live path.
- **Online/offline parity is the hard part.** Streaming velocity aggregates must equal what the batch backtest computes at the same event time: point-in-time snapshots, keyed state, leakage tests.
- **Operating under a budget, not a threshold.** Analyst capacity is fixed, so the system thresholds on the live score distribution to hold a fixed alert rate instead of a static cutoff that drifts with volume.
- **Class imbalance as a first-class constraint.** Accuracy is meaningless; every decision is cost-weighted loss or precision-recall at fixed alert rate.
- **Honest infra economics.** Streaming is specified against $0/free-tier ceilings with a local Docker substitute and a written upgrade path.

## Datasets

1. **Credit Card Fraud Detection (ULB / Kaggle)** — 284,807 transactions over two days, 492 frauds (0.172%), PCA-anonymized V1–V28 plus Time and Amount. Primary replay corpus. https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud
2. **IEEE-CIS Fraud Detection (Kaggle)** — ~590k transactions (433,836 train + 155,294 test) with ~3.4% positives, 400+ raw identity/transaction fields (card bin, device, email domain, addresses). Used for raw-field feature design and cross-corpus generalization. https://www.kaggle.com/c/ieee-fraud-detection/data
3. **Paytm Fraud Detection (Analytics Vidya DataHack)** — ~360k transactions, positive rate on the order of ~100 confirmed frauds in the training split. Stress case for alert-budget behavior under near-zero prevalence. DataHack platform slug `practice-problem-online-fraud-detection` — **canonical URL not re-verified at write time**; confirm before linking.

No other datasets are referenced; fraud rates come from each dataset's own page.

## Labeling plan

Real pipelines get labels from three sources with different lags and reliabilities; this repo simulates all three:

- **Chargebacks (authoritative, 3–14 days late).** `backtest/labels.py` assigns each true-positive transaction a lognormal lag (median ~4 days, capped at 14) and emits a `DelayedLabel` record to a labels topic. Anything scored before its label lands is "pending," never counted as correct or wrong at that timestamp.
- **Analyst review verdicts (fast, noisy, ~hours).** For the demo, a fraction of alerted transactions receive labels quickly with a small injected analyst error rate; this is where false-positive control is validated.
- **Backtest label maturity.** At cutoff T, evaluation uses only events whose label landed before T minus a maturity window (simulated lags, so wall-clock compresses to event time). Events inside the window are excluded from recall — never silently treated as negatives. That silent-negative shortcut is exactly the trap this design refuses.

## System architecture

```mermaid
flowchart LR
  GEN[synthetic or CSV producer] --> TXN[(stream: transactions)]
  TXN --> FEAT[feature consumer]
  RDS[(Redis keyed state)] <--> FEAT
  FEAT --> FTR[(stream: feature snapshots)]
  FTR --> SCORE[scorer service: IF + AE + MLP fusion]
  REG[(model registry)] --> SCORE
  SCORE --> SCR[(stream: scores)]
  SCR --> ALRT[alert budget + rules]
  ALRT --> ALO[(stream: alerts)]
  ALO --> API[FastAPI review API]
  LAB[label delay simulator] --> LBT[(stream: delayed labels)]
  LBT --> BT[prequential backtest]
  SCR --> BT
  ALRT --> CW[CloudWatch alarms + SNS email]
```

Data contracts: JSON records with event-time `ts` (epoch seconds), idempotency key `txn_id`, schema version. Topics compact by `txn_id` so duplicate sends collapse; consumers process each partition in event-time order, so late records recompute rather than corrupt windows. The feature snapshot emitted with every score is persisted (S3/Parquet) — the backtest replays that snapshot, not the raw stream, so the offline path sees byte-identical features to the online path.

## Tech stack

Python 3.11, PyTorch (autoencoder + MLP), scikit-learn (Isolation Forest, logistic baseline), FastAPI + uvicorn, Redis (online keyed state), Redpanda in Docker Compose (Kafka-compatible stream), pandas + PyArrow (Parquet replay), Docker, GitHub Actions CI, AWS: Kinesis Data Streams, Lambda, DynamoDB, SNS, CloudWatch, S3 (all free-tier-scoped, see Deployment).

## Models, baselines, and rationale for each

- **Classical baseline:** per-card amount z-score and transaction-count velocity rules + L2 logistic regression on point-in-time features. Cheap, auditable, and the number every fancy model must beat.
- **Isolation Forest (Liu et al., 2008):** trains on unlabeled streams, immune to label latency, catches morphologically odd events (amounts, bin/device combos). Score = negative mean path length, calibrated to [0,1] by rank.
- **Autoencoder (PyTorch):** reconstruction error on normalized transaction vectors. Unsupervised, so it keeps working during label droughts and flags novel attack patterns the supervised model has never seen labeled.
- **Supervised MLP (PyTorch) with focal loss:** consumes labeled (matured) data; focal loss down-weights the overwhelming negative class so the net trains on the hard 0.1%. Incremental mini-batch updates from the delayed-label topic are the "online learning" story; Adam with a small LR keeps drift updates stable.
- **Fusion:** rank-normalized weighted blend of all three, weights tuned on backtest cost loss at fixed alert budget. Rationale: unsupervised detectors cover the label-latency gap; the supervised model captures confirmed patterns; fusion dominates single-model variance.
- **Why accuracy is meaningless here:** at 0.172% positives, a model that never alerts is 99.828% accurate and catches zero fraud. Every metric in this repo is precision-recall at a fixed alert budget, PR-AUC, or cost-weighted loss; a confusion-matrix-free dashboard would be actively misleading.

## Evaluation metrics, error analysis, success targets

All numbers below are TARGETS for the demo pipeline, never achieved results.

- **Protocol:** time-based splits (train days 1–20, tune 21–25, eval 26–30 in event time); prequential test-then-train replay; the eval mask excludes events inside the label-maturity window.
- **Primary:** precision at fixed alert budget of 0.5% of transactions (TARGET >= 0.60 on ULB replay, prevalence-adjusted), recall at that budget (TARGET >= 0.45), PR-AUC (TARGET >= 0.30 vs baseline ~0.10).
- **Cost-weighted loss** (assumed unit costs, configurable): missed fraud = $120, alert = $8, silent correct = $0. TARGET: fused ensemble beats the logistic baseline by >= 25%.
- **Error analysis loop:** every weekly backtest buckets false negatives by score-source (did IF see it? AE? supervised?), amount decile, and velocity decile; false positives by rule-trigger vs model-trigger; drift watch via PSI on feature snapshots (TARGET alert if PSI > 0.2).

## Deployment design

- **Primary dev/demo environment: local Docker Compose** (Redpanda + Redis + API + producer), because always-on cloud streaming is the cost trap; the local path exercises identical code to the AWS path.
- **AWS path, $0 constraints** (ceilings from the classic AWS Free Tier; new accounts after mid-2025 get a credit-based plan, so re-check https://aws.amazon.com/free before provisioning and prefer credits over always-on):
  - Kinesis Data Streams: 500,000 shard-hours/month free — a single 24/7 shard (~744 h) is well inside; demo uses 2 shards (transactions, alerts).
  - Lambda: 1,000,000 requests and 400,000 GB-s/month free — scorer + feature updater, batched invocations of ~100 records; a 20k-events/day demo is ~0.6M invocations/month, inside ceiling.
  - API Gateway: 1M calls/month — review API fronting DynamoDB.
  - DynamoDB: 25 GB storage + 25 RCU/25 WCU free — alerts, scores, feature-state mirror.
  - SNS: 1M publishes/month + first 1M message deliveries free — email alerts.
  - CloudWatch: 10 alarms + 10 custom metrics free — alert-rate, score-histogram shift, consumer lag.
  - S3: 5 GB standard free — Parquet snapshots, model registry.
  - Not used always-on: ECS Fargate's ~30 vCPU-h/month free tier cannot run a 24/7 consumer (~550 vCPU-h); MSK (750 broker-h/month) is an option but Kinesis keeps one client. If a ceiling is exceeded: cut demo volume, or follow the upgrade path Redpanda -> MSK/Kinesis, Redis -> ElastiCache, Lambda -> Fargate, S3 snapshots -> Firehose.
- **Latency:** TARGET p99 event-in to score-out < 50 ms locally; < 250 ms on AWS acceptable (cold starts amortized by init-time model load).
- **Scaling:** stateless scorer scaled by partition count; keyed feature state in Redis/DynamoDB scales with card cardinality; no global lock anywhere.
- **Monitoring:** alert rate vs budget (page if >2x budget for 10 min), score PSI, consumer lag, label-arrival latency histogram, weekly backtest regression alert.

## Risks, failure modes, mitigations

- **Evaluation trap (scoring unlabeled events as negatives):** mitigated by maturity-window masking and prequential protocol; unit tests assert no future info in snapshots.
- **Duplicate/out-of-order events corrupting velocity state:** idempotency keys, compacted topics, event-time windows with allowed lateness.
- **Model drift / adversarial shift:** carders adapt weekly; mitigated by unsupervised coverage, PSI alarms, incremental refits, champion/challenger registry.
- **Label feedback loop poisoning:** online updates only from matured, deduplicated labels with a cap on per-minute update volume; a bad analyst batch cannot wreck the model in one window.
- **Free-tier overrun:** local-first design; every AWS usage number in the plan sits under the monthly ceiling with headroom; demo volume capped.
- **Solo 5-week scope risk:** the fused ensemble and AWS path are deferrable; the non-negotiable spine (stream, point-in-time features, prequential backtest, budget alerts) ships first.

## Week-by-week plan

- **Week 1 — Spine:** schemas, producer (ULB CSV -> transactions topic), Redpanda/Redis Compose, Parquet snapshotting, logistic baseline, CI green. Exit: replay of 284k events end-to-end in under 10 min.
- **Week 2 — Online features:** keyed sliding-window state, point-in-time snapshot builder, leakage tests, feature parity backtest (stream vs batch). Exit: parity diff < 1e-6 on 3 fields.
- **Week 3 — Models:** Isolation Forest, PyTorch autoencoder, focal-loss MLP; registry with versioned artifacts; offline training scripts. Exit: each model alone beats baseline on PR-AUC (TARGET).
- **Week 4 — Scoring + alerting:** fusion service on the stream, budget controller, rules layer, FastAPI review API, SNS/CloudWatch alert path. Exit: sustained 200 ev/s, alert rate within 10% of budget.
- **Week 5 — Label latency + backtest + polish:** delayed-label simulator, prequential harness, cost-weighted metrics, error-analysis notebook, README/results writeup, optional Lambda deploy. Exit: full backtest report with maturity-masked metrics.

## Repository layout

```
payment-fraud-streaming/
  README.md  LICENSE  Makefile  pyproject.toml  requirements.txt  .env.example
  Dockerfile  docker-compose.yml  .github/workflows/ci.yml
  docs/architecture.md  docs/evaluation-plan.md
  src/fraudstream/
    config.py
    stream/     records.py broker.py (topic contracts, Kafka/Redpanda client)
    producer/   generate.py (CSV + synthetic -> transactions)
    features/   transforms.py online.py (point-in-time keyed state)
    model/      iforest.py autoencoder.py mlp.py registry.py
    scorer/     fusion.py engine.py (score consumer loop)
    alerts/     budget.py rules.py notifier.py
    backtest/   labels.py replay.py metrics.py
    api/        app.py (FastAPI review + health)
  tests/        behavior-named pytest files
```

## Resume bullets

- Building an event-time streaming fraud platform (Redpanda/Kinesis, Redis online feature store, fused Isolation-Forest/autoencoder/focal-loss-MLP ensemble) targeting p99 < 50 ms scoring and >= 45% fraud recall at a fixed 0.5% alert budget, with a prequential backtest enforcing label-maturity masking against delayed fraud labels.
- Designing a $0 AWS deployment (Kinesis 500k shard-h, Lambda 1M req, DynamoDB/SNS/CloudWatch free tiers) with local Docker substitute and explicit upgrade path, cutting projected review cost by TARGET 25%+ versus logistic baseline via cost-weighted offline evaluation on 284k+ real transactions.

## Stretch goals

- River-based online updates (ADWIN drift detection) applied only after label maturity; A/B champion-challenger in the scorer.
- Graph features (shared device/email-domain/bin neighborhoods) computed incrementally.
- SHAP-style explanations attached to each alert; DynamoDB-backed review UI with verdict capture closing the loop.
- Exactly-once feature writes via Kafka transactions; Kinesis->Firehose->S3 archive with schema-registry enforcement.
- Live demo: Grafana dashboard + synthetic attack burst that trips the alert budget alarm.
