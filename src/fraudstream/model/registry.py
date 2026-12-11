"""Model registry: versioned artifacts + active-pointer swap.

Layout under MODEL_DIR:
    registry.json                  {"iforest": "v3", "ae": "v1", "mlp": "v7"}
    iforest/v3.json                metadata: train_window, params, metrics
    mlp/v7.pt + mlp/v7.json        weights + stats (mu/sigma)
Serving reads registry.json at startup and on SIGHUP; atomic write via
temp-file + os.replace. This module is WORKING for the json/metadata parts;
torch save/load hooks into the same structure.

Training entry point (Week 3 exit): python -m fraudstream.model.registry
--data-dir artifacts/data --model-dir artifacts/models
"""
from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class ModelMeta:
    name: str
    version: str
    train_start_ts: float
    train_end_ts: float
    metrics: dict[str, float]  # PR@budget etc; TARGETS recorded, filled by backtest
    created_at: float


class Registry:
    def __init__(self, root: Path) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def _pointer_file(self) -> Path:
        return self.root / "registry.json"

    def active(self) -> dict[str, str]:
        if self._pointer_file().exists():
            return json.loads(self._pointer_file().read_text())
        return {}

    def publish(self, meta: ModelMeta) -> None:
        """Write artifact metadata then atomically flip the active pointer."""
        d = self.root / meta.name
        d.mkdir(parents=True, exist_ok=True)
        payload: dict[str, Any] = {**meta.__dict__}
        tmp = d / f".{meta.version}.json.tmp"
        tmp.write_text(json.dumps(payload, indent=2, sort_keys=True))
        os.replace(tmp, d / f"{meta.version}.json")
        active = self.active()
        active[meta.name] = meta.version
        tmp = self.root / ".registry.json.tmp"
        tmp.write_text(json.dumps(active, indent=2, sort_keys=True))
        os.replace(tmp, self._pointer_file())

    def load_detector(self, name: str):
        """Instantiate + hydrate the active version of a detector.

        Implement per-model hydration in Week 3:
        - iforest: refit params from meta (sklearn pickle is forbidden here;
          rebuilding from the stored train window keeps artifacts auditable)
        - mlp/ae: torch.load state dict into _build_mlp/_build_torch_net,
          restore mu/sigma from meta sidecar.
        Until then returns the untrained detector (scores zeros) so the
        pipeline runs end-to-end from day one.
        """
        if name == "iforest":
            from fraudstream.model.iforest import IsolationForestDetector

            return IsolationForestDetector(version=self.active().get(name, "untrained"))
        if name == "ae":
            from fraudstream.model.autoencoder import AutoencoderDetector

            return AutoencoderDetector(version=self.active().get(name, "untrained"))
        if name == "mlp":
            from fraudstream.model.mlp import FraudMLPDetector

            return FraudMLPDetector(version=self.active().get(name, "untrained"))
        raise KeyError(f"unknown model: {name}")


def train_all(data_dir: Path, model_dir: Path, seed: int = 42) -> dict[str, str]:
    """CLI core: fit IF + AE on unlabeled train window, MLP on matured labels.

    Working orchestration; the split by time is the contract — never shuffle
    across the boundary (docs/evaluation-plan.md).
    """
    import numpy as np

    from fraudstream.features.transforms import FEATURE_NAMES
    from fraudstream.model.autoencoder import AutoencoderDetector
    from fraudstream.model.iforest import IsolationForestDetector
    from fraudstream.model.mlp import FraudMLPDetector

    parquets = sorted(Path(data_dir).glob("*.parquet"))
    if not parquets:  # pragma: no cover
        raise SystemExit(f"no parquet snapshots under {data_dir}; run producer --out first")
    import pandas as pd

    df = pd.concat(pd.read_parquet(p) for p in parquets).sort_values("ts").reset_index(drop=True)
    x = df[list(FEATURE_NAMES)].to_numpy(dtype=float)
    n_train = int(0.7 * len(df))
    reg = Registry(model_dir)
    trained_at = time.time()
    version = f"v{int(trained_at)}"
    window = (float(df.ts.iloc[0]), float(df.ts.iloc[n_train - 1]))
    IsolationForestDetector(version=version).fit(x[:n_train])
    reg.publish(ModelMeta("iforest", version, *window, {}, trained_at))
    AutoencoderDetector(version=version, epochs=8).fit(x[:n_train])
    reg.publish(ModelMeta("ae", version, *window, {}, trained_at))
    y = (df["is_fraud"].to_numpy() if "is_fraud" in df.columns else np.zeros(len(df))).astype(int)
    FraudMLPDetector(version=version, seed=seed).fit(x[:n_train], y[:n_train])
    reg.publish(ModelMeta("mlp", version, *window, {}, trained_at))
    return reg.active()


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--model-dir", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    print(json.dumps(train_all(a.data_dir, a.model_dir, a.seed), indent=2))
