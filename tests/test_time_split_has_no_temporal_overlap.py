"""Time-based splits: no overlap, no shuffle, train strictly precedes eval."""
from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("pandas")
import pandas as pd  # noqa: E402

from fraudstream.backtest.metrics import time_based_split


def test_split_boundaries_are_temporal() -> None:
    df = pd.DataFrame({"ts": np.arange(1000.0), "y": np.random.default_rng(0).integers(0, 2, 1000)})
    train, tune, eval_ = time_based_split(df, 0.7, 0.15)
    assert train.ts.max() <= tune.ts.min()
    assert tune.ts.max() <= eval_.ts.min()
    assert len(train) + len(tune) + len(eval_) == len(df)


def test_unsorted_input_is_rejected_not_silently_leaked() -> None:
    df = pd.DataFrame({"ts": [3.0, 1.0, 2.0, 4.0]})
    with pytest.raises(ValueError):
        time_based_split(df, 0.5, 0.25)
