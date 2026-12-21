"""Transaction producer: replay a Kaggle CSV or generate a synthetic stream.

Working as-is for CSV (ULB columns Time, V1..V28, Amount) and synthetic mode.
Run:
    python -m fraudstream.producer.generate --csv artifacts/data/creditcard.csv \
        --events-per-second 200
    python -m fraudstream.producer.generate --synthetic --limit 5000 \
        --out artifacts/synthetic.parquet

Synthetic mode embeds attack patterns (card-testing bursts, geo-switch sprees,
amount spikes) so the pipeline can be demonstrated without waiting for rare
positives; fraud flags feed backtest/labels.py.
"""
from __future__ import annotations

import argparse
import random
import time
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

from fraudstream.stream.records import Transaction


@dataclass
class LabeledTransaction:
    txn: Transaction
    is_fraud: bool  # synthetic/CSV ground truth; DELAYED via labels.py, never streamed inline


def transactions_from_ulb_csv(path: str | Path, limit: int | None = None) -> Iterator[LabeledTransaction]:
    """Yield Transactions from a Credit-Card-Fraud (ULB) CSV.

    ULB exposes only anonymized V-features + Time + Amount; identity fields are
    synthesized deterministically from row index so downstream keyed state has
    realistic cardinality. Time is seconds since first transaction -> epoch base.
    """
    import pandas as pd

    df = pd.read_csv(path)
    if limit:
        df = df.head(limit)
    t0 = 1_600_000_000.0
    for i, row in enumerate(df.itertuples(index=False)):
        amount = float(row.Amount)
        yield LabeledTransaction(
            txn=Transaction(
                txn_id=f"u{i:07d}",
                ts=t0 + float(row.Time),
                amount=amount,
                card_id=f"card{int(abs(row.V1) * 500) % 4000}",
                merchant_id=f"m{int(abs(row.V2) * 100) % 900}",
                category=["pos", "online", "atm", "transfer"][i % 4],
                country="US",
                device_id=f"dev{i % 12000}",
                card_present=amount < 100 and i % 3 == 0,
            ),
            is_fraud=bool(int(row.Class)),
        )


def synthetic_stream(
    limit: int = 10_000,
    seed: int = 42,
    fraud_rate: float = 0.01,
    start_ts: float = 1_600_000_000.0,
) -> Iterator[LabeledTransaction]:
    """Reproducible generator: lognormal legit spend + periodic fraud patterns.

    Patterns are deliberately learnable from velocity/country features so a
    fused ensemble can beat the z-score baseline on this stream (TARGET, to be
    confirmed by backtest, not claimed).
    """
    rng = random.Random(seed)
    for i in range(limit):
        ts = start_ts + i * rng.uniform(0.2, 6.0)
        card = f"card{rng.randrange(2000)}"
        fraud = rng.random() < fraud_rate
        country = "US"
        if fraud:
            mode = rng.choice(["card_test", "geo_switch", "amount_spike"])
            if mode == "card_test":  # many small auths, fast, new-ish card
                amount = rng.uniform(0.5, 3.0)
                ts -= rng.uniform(0.0, 5.0)  # inject out-of-order pressure
                country = rng.choice(["NG", "RU", "BR"])
            elif mode == "geo_switch":
                amount = rng.uniform(80, 400)
                country = rng.choice(["IN", "VN", "KZ"])
            else:
                amount = rng.uniform(1500, 9000)
        else:
            amount = min(rng.lognormvariate(2.7, 1.1), 800.0)
        yield LabeledTransaction(
            txn=Transaction(
                txn_id=f"s{i:07d}",
                ts=ts,
                amount=amount,
                card_id=card,
                merchant_id=f"m{rng.randrange(300)}",
                category=rng.choice(["pos", "online", "atm"]),
                country=country,
                device_id=f"dev{rng.randrange(5000)}",
                email_domain=rng.choice(["gmail.com", "yahoo.com", "temp-mail.io"]),
                card_present=rng.random() < 0.6,
            ),
            is_fraud=fraud,
        )


def emit(client: object, topic: str, batch: list[LabeledTransaction]) -> None:
    """Send a batch of transactions. `client` follows stream.broker.JsonClient."""
    for lt in batch:
        client.send(topic, lt.txn.txn_id, lt.txn.to_dict())  # type: ignore[attr-defined]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--csv", help="ULB creditcard.csv path")
    src.add_argument("--synthetic", action="store_true")
    ap.add_argument("--limit", type=int, default=10_000)
    ap.add_argument("--events-per-second", type=float, default=0.0)
    ap.add_argument("--out", help="also write Parquet (for CI/backtest)")
    ap.add_argument("--brokers", default=None, help="default: KAFKA_BROKERS env")
    args = ap.parse_args()

    it = (
        transactions_from_ulb_csv(args.csv, args.limit)
        if args.csv
        else synthetic_stream(args.limit)
    )

    rows = []
    client = None
    if not args.out:
        from fraudstream.config import get_settings
        from fraudstream.stream.broker import KafkaJsonClient

        settings = get_settings()
        client = KafkaJsonClient(args.brokers or settings.kafka_brokers)
        topic = settings.topic_transactions

    for n, lt in enumerate(it):
        rows.append(
            {**lt.txn.to_dict(), "is_fraud": int(lt.is_fraud)}
        )
        if client is not None:
            client.send(topic, lt.txn.txn_id, lt.txn.to_dict())
            if args.events_per_second > 0:
                time.sleep(1.0 / args.events_per_second)
        if args.out and n + 1 >= args.limit:
            break

    if args.out:
        import pandas as pd

        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_parquet(args.out, index=False)
        print(f"wrote {len(rows)} rows -> {args.out}")
    if client is not None:
        client.close()  # type: ignore[union-attr]
        print(f"emitted {len(rows)} transactions")


if __name__ == "__main__":
    main()
