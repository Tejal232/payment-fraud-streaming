"""API contract: /score returns fused score + point-in-time features.

Runs the whole request path in-process (heuristic fallback, no registry, no
broker). Guards the promise that the API and the stream scorer agree.
"""
from __future__ import annotations

import pytest


@pytest.fixture()
def client():
    fastapi = pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from fraudstream.api.app import app

    return TestClient(app)


def test_health_ok(client) -> None:
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["ok"] is True


def test_score_endpoint_returns_fused_and_features(client) -> None:
    r = client.post("/score", json={
        "txn_id": "api1", "ts": 1_600_000_000.0, "amount": 250.0, "card_id": "c9",
    })
    assert r.status_code == 200
    body = r.json()
    assert 0.0 <= body["per_model"]["fused"] <= 1.0
    assert "amount_z_24h" in body["features"]
    assert body["latency_ms"] >= 0


def test_score_validates_amount(client) -> None:
    r = client.post("/score", json={"amount": -5, "card_id": "c1"})
    assert r.status_code == 422
