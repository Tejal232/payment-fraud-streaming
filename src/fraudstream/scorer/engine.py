"""Score engine: reads feature snapshots, runs detectors, fuses, emits.

Shared core (`ScoreEngine.score_batch`) is used by both the live consumer
(`run_forever`, python -m fraudstream.scorer.engine) and the backtest replay,
which is what makes offline metrics describe the live path.
"""
from __future__ import annotations

import json
import time
from collections import deque
from collections.abc import Iterable, Sequence
from pathlib import Path

import numpy as np

from fraudstream.config import Settings, get_settings
from fraudstream.features.transforms import FEATURE_NAMES, heuristic_score
from fraudstream.model.base import Detector
from fraudstream.model.registry import Registry
from fraudstream.scorer.fusion import fuse
from fraudstream.stream.broker import JsonClient
from fraudstream.stream.records import FeatureSnapshot, ScoreRecord


class ScoreEngine:
    """Fuses detector outputs into one alertable score.

    Each member keeps a rolling window of the scores it has already emitted, and
    fusion ranks against that history rather than the current batch. Without it a
    one-event poll -- the normal shape of a trickle stream, and the only shape the
    prequential replay uses -- would fuse every transaction to the same 0.5.
    """

    def __init__(self, detectors: Sequence[Detector], weights: dict[str, float],
                 feature_names: Sequence[str] = FEATURE_NAMES,
                 reference_size: int = 4096) -> None:
        self.detectors = list(detectors)
        self.weights = weights
        self.feature_names = list(feature_names)
        self.reference_size = int(reference_size)
        self._refs: dict[str, deque[float]] = {}

    @classmethod
    def from_registry(cls, settings: Settings | None = None) -> ScoreEngine:
        settings = settings or get_settings()
        reg = Registry(settings.model_dir)
        detectors = [reg.load_detector(name) for name in ("iforest", "ae", "mlp")]
        return cls(detectors, settings.fusion_weights)

    def _reference(self, name: str) -> np.ndarray | None:
        """This member's recent scores, empty until enough stream has passed."""
        buf = self._refs.get(name)
        if not buf:
            return None
        return np.fromiter(buf, dtype=np.float64, count=len(buf))

    def score_batch(self, snaps: list[FeatureSnapshot]) -> list[ScoreRecord]:
        """Vectorized: build matrix, per-model scores, rank fusion.

        When no detector is trained yet the heuristic z-score fallback keeps
        the stream flowing (registry versions read "untrained"); the alert
        layer downgrades those alerts to `review` only.
        """
        if not snaps:
            return []
        x = np.array([[s.features.get(f, 0.0) for f in self.feature_names] for s in snaps])
        per_model: dict[str, np.ndarray] = {}
        versions: dict[str, str] = {}
        for det in self.detectors:
            per_model[det.name] = det.score(x)
            versions[det.name] = getattr(det, "version", "?")
        trained = [k for k, v in versions.items() if v != "untrained"]
        if trained:
            # fuse only trained members; an untrained detector emits zeros and
            # would anchor the middle of every fused score
            fused = fuse(
                {k: per_model[k] for k in trained},
                self.weights,
                {k: self._reference(k) for k in trained},
            )
            # Published after ranking, so an event is never ranked against itself.
            for k in trained:
                buf = self._refs.setdefault(k, deque(maxlen=self.reference_size))
                buf.extend(float(v) for v in np.asarray(per_model[k]).ravel())
        else:
            fused = np.array([heuristic_score(s.features) for s in snaps])
            per_model["heuristic"] = fused
        return [
            ScoreRecord(
                txn_id=s.txn_id,
                ts=s.ts,
                per_model={k: float(np.asarray(v)[i]) for k, v in per_model.items()} | {"fused": float(fused[i])},
                model_versions=versions,
            )
            for i, s in enumerate(snaps)
        ]


def run_forever(client: JsonClient, engine: ScoreEngine, settings: Settings,
                max_idle_polls: int | None = None) -> None:
    """Consume features -> emit scores. Working loop; commit-after-sink is
    wired to the real Kafka consumer in Week 4 (see broker.KafkaJsonClient).
    """
    idle = 0
    while max_idle_polls is None or idle < max_idle_polls:
        batch = [FeatureSnapshot.from_dict(d) for d in client.poll(settings.topic_features, 100)]
        if not batch:
            idle += 1
            time.sleep(0.05)
            continue
        idle = 0
        t0 = time.monotonic()
        for rec in engine.score_batch(batch):
            rec.latency_ms = (time.monotonic() - t0) * 1000.0
            client.send(settings.topic_scores, rec.txn_id, rec.to_dict())


def dump_scores(path: Path, records: Iterable[ScoreRecord]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        for r in records:
            fh.write(json.dumps(r.to_dict(), sort_keys=True) + "\n")


if __name__ == "__main__":
    from fraudstream.stream.broker import KafkaJsonClient

    s = get_settings()
    cli = KafkaJsonClient(s.kafka_brokers, group_id="scorer")
    run_forever(cli, ScoreEngine.from_registry(s), s)
