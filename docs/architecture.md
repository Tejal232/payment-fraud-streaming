# Architecture

End-to-end contract for the streaming fraud platform. The README states intent; this file pins interfaces so the online path (producer -> alerts) and the offline path (backtest replay) are the same code, not lookalikes.

## Topology (local = production shape)

```
producer --> [transactions] --> feature-consumer --> [features] --> scorer --> [scores] --> alerter --> [alerts] --> FastAPI / SNS
                                   |                                                            ^
                                 Redis <---- keyed windowed state                              |
label-simulator --> [labels] ------------------------------------------------- backtest ------┘
```

Docker Compose services: `redpanda` (single node, Kafka-compatible), `redis`, `api` (FastAPI), `producer` (replay loop), `worker` (feature consumer + scorer + alerter, one process for local simplicity).

## Stream contracts (JSON, schema_version field)

| Topic | Key | Retention | Record |
|---|---|---|---|
| `transactions` | `txn_id` | 7d | `{txn_id, ts, amount, card_id, merchant_id, category, country, device_id, email_domain, card_present, schema_version}` |
| `features` | `txn_id` | 7d | `{txn_id, ts, features: {name: float}, raw: {...}}` — the point-in-time snapshot |
| `scores` | `txn_id` | 7d | `{txn_id, ts, per_model: {iforest, ae, mlp, fused}, model_versions, latency_ms}` |
| `alerts` | `txn_id` | 30d | `{txn_id, ts, score, reason, action: block|review|release}` |
| `labels` | `txn_id` | 30d | `{txn_id, label_ts, txn_ts, label: 0|1, source: chargeback|analyst}` |

Rules:
- Event time is `ts` (epoch seconds) from the source dataset; processing time is recorded separately as `latency_ms = ts_received - ts`. All windows use event time.
- Idempotency: every consumer keys by `txn_id` and drops duplicates within its state TTL. At-least-once delivery + idempotent sinks beats exactly-once complexity for a solo build.
- Allowed lateness: 15 min. Out-of-order records past lateness still emit features/scores but are excluded from windowed aggregates (flagged `late: true`) so the backtest can measure the cost of that choice.

## Feature state (Redis)

Per-key sliding counters implemented as bucketed hashes (`bucket = ts // bucket_seconds`):

- `card:{id}:cnt:{window}` — transaction counts for 60s / 1h / 24h windows
- `card:{id}:amt:{window}` — amount sums (mean/std via sum + sumsq buckets)
- `card:{id}:countries` — hyperloglog-lite (Python set) of distinct countries, 24h
- `device:{id}:cards`, `bin:{prefix}:cnt` — cross-entity velocity

`features/online.py` exposes `PointInTimeFeatureStore.snapshot(txn) -> dict` which reads **only** buckets strictly older than the current event after folding in the current txn. The same function is called by the live consumer and the backtest replay; that single call site is the parity guarantee. Parity test: replay 10k events twice (once through the broker, once in-process) and assert identical snapshots.

## Scorer

`scorer/engine.py` consumes `features`, calls registered models, fuses by rank-normalized weighted average (`scorer/fusion.py`), writes `scores`. Model artifacts come from `model/registry.py`: a directory of `{version, path, train_window, metrics, active}` where exactly one version is `active` per model name; swapping = atomically rewriting the registry pointer. No in-place model mutation in the serving path; online updates happen in a separate job that produces a new registry version.

## Alerter and budget

`alerts/budget.py` is a token bucket sized to the alert budget (TARGET 0.5% of trailing-1h volume, floor 5/h). Above-burst scores queue for review instead of paging. `alerts/rules.py` deterministic overrides (amount ceiling, country switch on fresh card) bypass the fuse but still consume budget. Release/block decisions are append-only records; the API never mutates them.

## Offline backtest = replay of the live code

`backtest/replay.py` feeds Parquet events into the same `PointInTimeFeatureStore`, scorer engine, and budget controller, in event-time order, performing test-then-train: score first, apply matured labels, then optional incremental fit. There is no second scoring implementation.

## AWS mapping (and why local stays primary)

| Local | AWS | Free-tier ceiling | Note |
|---|---|---|---|
| Redpanda | Kinesis Data Streams | 500k shard-h/month | 1 shard = 744 h/month; 2 shards trivially inside |
| worker process | Lambda (batched) | 1M req + 400k GB-s/month | 20k ev/day at batch 100 ~= 0.6M req/month |
| Redis state | DynamoDB | 25 GB + 25 RCU/WCU | bucket-per-item, TTL attribute |
| alerts sink | DynamoDB + SNS + CloudWatch alarms | 1M SNS pub; 10 alarms/10 metrics | email + alarm on alert-rate breach |
| Parquet snapshots | S3 | 5 GB standard | ULB is ~150 MB uncompressed |

Fargate/MSK excluded from the $0 design (free tier cannot cover 24/7 consumers). Upgrade path when volume exceeds Lambda ceilings: Kinesis Data Analytics or one Fargate service for the worker; when state exceeds 25 GB or needs sub-ms reads: ElastiCache Redis; when topics need Kafka semantics (transactions, compaction): MSK. All code is broker-agnostic above `stream/broker.py`.
