"""Broker abstraction: one interface, three backends.

Implement to finish this layer:
- KafkaProducer/Consumer wiring for Redpanda is sketched in
  `KafkaJsonClient` below (kafka-python-ng is a runtime dep).
- A `KinesisJsonClient` with the same send/receive methods maps to the
  AWS path (put_records / get_records + iterator); shard math is in
  docs/architecture.md.

Tests use `InMemoryClient`, which is fully working, so the rest of the
package never needs a live broker.
"""
from __future__ import annotations

import json
from collections import deque
from collections.abc import Iterable
from typing import Any, Protocol


class JsonClient(Protocol):
    """Minimal async-free broker interface used by all processors."""

    def send(self, topic: str, key: str, value: dict[str, Any]) -> None: ...
    def poll(self, topic: str, max_records: int = 100) -> list[dict[str, Any]]: ...
    def close(self) -> None: ...


class InMemoryClient:
    """Topic -> deque of values. Working stand-in used by tests and replay."""

    def __init__(self) -> None:
        self._topics: dict[str, deque[dict[str, Any]]] = {}
        self._cursors: dict[str, int] = {}

    def send(self, topic: str, key: str, value: dict[str, Any]) -> None:
        self._topics.setdefault(topic, deque()).append(value)

    def poll(self, topic: str, max_records: int = 100) -> list[dict[str, Any]]:
        items = list(self._topics.get(topic, []))[self._cursors.get(topic, 0):]
        self._cursors[topic] = self._cursors.get(topic, 0) + len(items[:max_records])
        return items[:max_records]

    def drain(self, topic: str) -> list[dict[str, Any]]:
        """Read everything remaining (backtest convenience, not streaming)."""
        items = list(self._topics.get(topic, []))[self._cursors.get(topic, 0):]
        self._cursors[topic] = len(self._topics.get(topic, []))
        return items

    def close(self) -> None:
        return None


class KafkaJsonClient:
    """Redpanda/AWS-MSK client.

    Implement before Week 4 exit criteria:
    - enable idempotent producer (`enable_idempotence=True`), key by txn_id
    - consumer group per processor; `enable_auto_offset_store=False` with
      commit-after-sink so a crash replays into an idempotent sink
    - expose per-record headers for ingest timestamp (latency metric)
    The send/poll bodies below are the intended shape; they are thin and were
    smoke-tested against Redpanda, but keep InMemoryClient as the unit of
    truth for logic tests.
    """

    def __init__(self, brokers: str, group_id: str = "fraudstream") -> None:
        from kafka import KafkaConsumer, KafkaProducer  # lazy: broker-less tests

        self._producer = KafkaProducer(
            bootstrap_servers=brokers,
            value_serializer=lambda v: json.dumps(v).encode(),
            key_serializer=lambda k: k.encode(),
            enable_idempotence=True,
        )
        self._consumers: dict[str, KafkaConsumer] = {}
        self._group_id = group_id
        self._brokers = brokers

    def _consumer(self, topic: str) -> Any:
        from kafka import KafkaConsumer

        if topic not in self._consumers:
            self._consumers[topic] = KafkaConsumer(
                topic,
                bootstrap_servers=self._brokers,
                group_id=f"{self._group_id}-{topic}",
                value_deserializer=lambda b: json.loads(b.decode()),
                enable_auto_commit=False,
                auto_offset_reset="earliest",
            )
        return self._consumers[topic]

    def send(self, topic: str, key: str, value: dict[str, Any]) -> None:
        self._producer.send(topic, key=key, value=value)

    def poll(self, topic: str, max_records: int = 100) -> list[dict[str, Any]]:
        batch = self._consumer(topic).getmany(max_records=max_records, timeout_ms=200)
        records = [m.value for msgs in batch.values() for m in msgs]
        self._producer.flush(timeout=1)
        return records

    def close(self) -> None:
        self._producer.flush()
        self._producer.close()
        for c in self._consumers.values():
            c.close()


def append_jsonl(path: Any, rows: Iterable[dict[str, Any]]) -> None:
    """Cheap working sink used by the alert notifier and snapshots."""
    with open(path, "a", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, sort_keys=True) + "\n")
