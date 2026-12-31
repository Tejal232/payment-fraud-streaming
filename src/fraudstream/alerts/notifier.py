"""Alert sink: scores topic in, alerts topic + local jsonl + (AWS) out.

Live path consumes `scores`, joins the feature snapshot's rules, asks the
budget controller, and writes AlertRecord. The AWS notifier is an interface:
implement `SnsNotifier.publish` behind a flag (SNS free tier: 1M pub/month);
CloudWatch custom metric for alert-rate alarm is emitted in Week 4.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Protocol

from fraudstream.alerts.budget import AlertBudgetController
from fraudstream.config import Settings, get_settings
from fraudstream.stream.broker import JsonClient
from fraudstream.stream.records import AlertRecord, ScoreRecord


class Notifier(Protocol):
    def publish(self, alert: AlertRecord) -> None: ...


class JsonlNotifier:
    """Working sink: append alerts to a file (also what the API tail reads)."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def publish(self, alert: AlertRecord) -> None:
        with open(self.path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(alert.to_dict(), sort_keys=True) + "\n")


class SnsNotifier:
    """Implement in Week 4 behind AWS_ENABLED: boto3 publish to the topic
    from settings; batch/limit to protect the 1M publishes/month ceiling.
    """

    def __init__(self, topic_arn: str) -> None:
        self.topic_arn = topic_arn

    def publish(self, alert: AlertRecord) -> None:  # pragma: no cover
        raise NotImplementedError("boto3 sns.publish — keep OFF the free-tier budget")


def run_alert_loop(client: JsonClient, budget: AlertBudgetController,
                   notifier: Notifier, settings: Settings,
                   max_idle_polls: int | None = None) -> None:
    """Consume scores -> budgeted alerts. `reason` bookkeeping for FP analysis."""
    idle = 0
    while max_idle_polls is None or idle < max_idle_polls:
        batch = client.poll(settings.topic_scores, 100)
        if not batch:
            idle += 1
            time.sleep(0.05)
            continue
        idle = 0
        recs = [ScoreRecord.from_dict(raw) for raw in batch]
        # Stamp the volume with the event time it was observed at: the budget is a
        # rate over a trailing window, so undated volume never ages out.
        budget.observe(len(recs), now=max((r.ts for r in recs), default=time.time()))
        # Spend the bucket highest-score first. Candidates above the gate outnumber
        # the tokens by design, so polling order would hand the alert budget to
        # whichever ordinary transaction the broker delivered first and starve the
        # ones the ensemble was most sure about.
        recs.sort(key=lambda r: r.per_model.get("fused", 0.0), reverse=True)
        for rec in recs:
            if rec.per_model.get("fused", 0.0) >= 0.5 and budget.try_alert(rec.ts):
                alert = AlertRecord(txn_id=rec.txn_id, ts=rec.ts,
                                    score=rec.per_model["fused"], reason="model")
                client.send(settings.topic_alerts, alert.txn_id, alert.to_dict())
                notifier.publish(alert)


if __name__ == "__main__":
    from fraudstream.stream.broker import KafkaJsonClient

    s = get_settings()
    run_alert_loop(
        KafkaJsonClient(s.kafka_brokers, group_id="alerter"),
        AlertBudgetController(rate=s.alert_budget_rate, floor_per_hour=s.alert_budget_floor_per_hour),
        JsonlNotifier(Path("artifacts/alerts.jsonl")),
        s,
    )
