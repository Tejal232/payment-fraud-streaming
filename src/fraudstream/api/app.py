"""FastAPI: analyst-facing review surface + health/metrics probes.

Working endpoints:
- GET  /health            process liveness (compose healthcheck hits this)
- POST /score             one raw transaction -> live FeatureSnapshot + score
- GET  /alerts/recent     tail of the local alerts jsonl (newest first)
- GET  /models            registry pointer (champion/challenger visibility)

Week 4 additions: verdict capture POST /alerts/{txn_id}/verdict appended to the
labels topic (analyst path of the labeling plan), DynamoDB/S3 read adapters
behind a flag. Keep this layer thin — every decision belongs to engine/budget
code that the backtest also runs.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

from fastapi import FastAPI
from pydantic import BaseModel, Field

from fraudstream.config import get_settings
from fraudstream.features.online import PointInTimeFeatureStore
from fraudstream.model.registry import Registry
from fraudstream.scorer.engine import ScoreEngine
from fraudstream.stream.records import Transaction

app = FastAPI(title="fraudstream review API", version="0.1.0")

_store = PointInTimeFeatureStore()
_engine: ScoreEngine | None = None
_state = {"engine_warm": False}


def get_engine() -> ScoreEngine:
    global _engine
    if _engine is None:
        # from_registry tolerates an empty registry: detectors score zeros and
        # the heuristic fallback answers, so the API runs before Week 3.
        _engine = ScoreEngine.from_registry(get_settings())
        _state["engine_warm"] = True
    return _engine


class TxnIn(BaseModel):
    txn_id: str = Field(default_factory=lambda: f"api{time.time_ns()}")
    ts: float = Field(default_factory=time.time)
    amount: float = Field(ge=0)
    card_id: str
    merchant_id: str = "m0"
    category: str = "online"
    country: str = "US"
    device_id: str = ""
    card_present: bool = True


@app.get("/health")
def health() -> dict[str, object]:
    return {"ok": True, "engine_warm": _state["engine_warm"]}


@app.post("/score")
def score(txn: TxnIn) -> dict[str, object]:
    """Single-record live score. Same code path as the stream consumer."""
    t = Transaction(**txn.model_dump())
    t0 = time.monotonic()
    snap = _store.snapshot(t)
    rec = get_engine().score_batch([snap])[0]
    rec.latency_ms = (time.monotonic() - t0) * 1000.0
    return {**rec.to_dict(), "features": snap.features}


@app.get("/alerts/recent")
def recent_alerts(limit: int = 20) -> list[dict[str, object]]:
    path = Path("artifacts/alerts.jsonl")
    if not path.exists():
        return []
    rows = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue  # torn tail line from a crash — skip, never fail reads
    return rows[-limit:][::-1]


@app.get("/models")
def models() -> dict[str, str]:
    s = get_settings()
    return Registry(s.model_dir).active()


# Compose/Docker entrypoint keeps uvicorn in the Dockerfile CMD; this guard is
# for bare `python -m fraudstream.api.app` runs.
if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=get_settings().api_port)
