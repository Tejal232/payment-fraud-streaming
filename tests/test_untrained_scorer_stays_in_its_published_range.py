"""The untrained scorer must still honour the published fused range.

`per_model["fused"]` is documented (and asserted at the API) to live in [0, 1],
and the alert layer thresholds it at `>= 0.5`. Before the detectors are trained
the engine emits the raw heuristic z-score baseline there, which is unbounded
below: a card whose spend history is large and steady makes every ordinary
small purchase score deeply negative, so the live `/score` response breaks its
own contract and any "average score" read off it is meaningless.
"""
from __future__ import annotations

import pytest


def _feats(amount: float, hist_n: float = 30.0, hist_mean: float = 1000.0) -> dict[str, float]:
    """Point-in-time features for `amount` against a card with a tight history."""
    from fraudstream.features.transforms import WindowAgg, build_features
    from fraudstream.stream.records import Transaction

    var = 100.0  # std 10 on a 1000 mean: an ordinary, well-behaved card
    agg = WindowAgg(hist_n, hist_n * hist_mean, hist_n * (hist_mean**2 + var))
    txn = Transaction(
        txn_id="t", ts=1_600_000_000, amount=amount, card_id="c1", merchant_id="m",
        category="online", country="US", device_id="d", card_present=True,
    )
    return build_features(txn, WindowAgg(1, amount, amount**2), agg, agg, 1)


def test_routine_small_purchase_on_a_big_spend_card_is_benign_not_negative() -> None:
    from fraudstream.features.transforms import heuristic_score

    features = _feats(amount=1.0)
    assert features["amount_z_1h"] < -30.0  # the setup: far below this card's norm
    assert 0.0 <= heuristic_score(features) <= 1.0


def test_heuristic_still_separates_a_benign_txn_from_a_suspicious_one() -> None:
    """Clamping must not flatten the signal: the outlier keeps scoring higher."""
    from fraudstream.features.transforms import heuristic_score

    tiny = heuristic_score(_feats(amount=1.0))
    typical = heuristic_score(_feats(amount=1000.0))
    outlier = heuristic_score(_feats(amount=9000.0))
    assert tiny == typical == 0.0 or tiny <= typical
    assert outlier > typical
    assert all(0.0 <= s <= 1.0 for s in (tiny, typical, outlier))


def test_score_batch_never_leaves_the_unit_interval() -> None:
    pytest.importorskip("numpy")
    from fraudstream.features.transforms import FEATURE_NAMES
    from fraudstream.scorer.engine import ScoreEngine
    from fraudstream.stream.records import FeatureSnapshot

    engine = ScoreEngine(detectors=[], weights={}, feature_names=list(FEATURE_NAMES))
    snaps = [
        FeatureSnapshot(
            txn_id=f"t{i}", ts=1_600_000_000 + i, features=_feats(amount=a), raw={},
            late=False, schema_version=1,
        )
        for i, a in enumerate([1.0, 1000.0, 9000.0])
    ]
    fused = [r.per_model["fused"] for r in engine.score_batch(snaps)]
    assert all(0.0 <= s <= 1.0 for s in fused), fused


@pytest.mark.parametrize("amount", [1.0, 250.0, 9000.0])
def test_api_score_endpoint_holds_its_range_under_real_traffic(amount: float) -> None:
    """Same card, warm history, then an out-of-contract probe."""
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from fraudstream.api.app import app

    client = TestClient(app)
    card = f"c_probe_{int(amount)}"
    # Spread matters: an all-identical history leaves std 0 and z collapses to 0,
    # which is exactly the case that hides the sign error from the endpoint.
    history = [900.0, 1100.0, 950.0, 1050.0, 1000.0, 1150.0, 850.0, 1000.0]
    for i, hist in enumerate(history):
        client.post("/score", json={"ts": 1_600_000_000.0 + i, "amount": hist, "card_id": card})
    r = client.post("/score", json={"ts": 1_600_000_100.0, "amount": amount, "card_id": card})
    assert r.status_code == 200
    body = r.json()
    assert abs(body["features"]["amount_z_1h"]) > 1.0  # the probe reaches the scorer
    assert 0.0 <= body["per_model"]["fused"] <= 1.0, body["per_model"]
