"""Fusion must be monotone in every member and robust to missing members."""
from __future__ import annotations

import numpy as np

from fraudstream.scorer.fusion import fuse, rank_norm


def test_higher_member_score_never_lowers_fused_ranking() -> None:
    base = {"a": np.array([0.1, 0.5, 0.9]), "b": np.array([0.2, 0.4, 0.8])}
    fused = fuse(base, {"a": 0.5, "b": 0.5})
    assert list(np.argsort(fused)) == [0, 1, 2]
    boosted = fuse({"a": np.array([0.1, 0.5, 0.95]), "b": base["b"]}, {"a": 0.5, "b": 0.5})
    assert boosted[2] >= fused[2]


def test_missing_or_untrained_member_is_skipped_not_weighted_as_zero() -> None:
    per_model = {"iforest": np.array([0.9, 0.1])}  # ae/mlp absent (untrained)
    weights = {"iforest": 0.5, "ae": 0.5, "mlp": 0.0}
    fused = fuse(per_model, weights)
    np.testing.assert_allclose(fused, [2 / 3, 1 / 3])  # (rank+1)/(n+1), present keys only


def test_rank_norm_bounds() -> None:
    r = rank_norm(np.array([5.0, -2.0, 3.0, 3.0]))
    assert r.min() > 0 and r.max() <= 1.0
