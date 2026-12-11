"""Autoencoder anomaly detector (PyTorch) — unsupervised, reconstruction error.

Why: complements Isolation Forest on multivariate structure (a burst of small
amounts is individually ordinary but jointly anomalous); also label-latency
immune. Output score = normalized per-row reconstruction MSE.
"""
from __future__ import annotations

import numpy as np


def _build_torch_net(d_in: int, hidden: int = 32):
    import torch.nn as nn

    return nn.Sequential(
        nn.Linear(d_in, hidden),
        nn.ReLU(),
        nn.Linear(hidden, max(d_in // 3, 4)),  # bottleneck
        nn.ReLU(),
        nn.Linear(max(d_in // 3, 4), hidden),
        nn.ReLU(),
        nn.Linear(hidden, d_in),
    )


class AutoencoderDetector:
    name = "ae"

    def __init__(self, version: str = "v0", hidden: int = 32, lr: float = 1e-3,
                 epochs: int = 20, seed: int = 42) -> None:
        self.version = version
        self.hidden = hidden
        self.lr = lr
        self.epochs = epochs
        self.seed = seed
        self._net = None
        self._mu: np.ndarray | None = None
        self._sigma: np.ndarray | None = None
        self._train_ref: np.ndarray | None = None  # reference errors for ranking

    def fit(self, x: np.ndarray) -> "AutoencoderDetector":
        import torch

        torch.manual_seed(self.seed)
        self._mu = x.mean(axis=0)
        self._sigma = x.std(axis=0) + 1e-6
        z = self._standardize(x)
        net = _build_torch_net(x.shape[1], self.hidden)
        opt = torch.optim.Adam(net.parameters(), lr=self.lr)
        data = torch.tensor(z, dtype=torch.float32)
        net.train()
        for _ in range(self.epochs):  # full-batch is fine at demo scale
            loss = torch.nn.functional.mse_loss(net(data), data)
            opt.zero_grad()
            loss.backward()
            opt.step()
        net.eval()
        self._net = net
        self._train_ref = self._recon_error(x)
        return self

    def _standardize(self, x: np.ndarray) -> np.ndarray:
        return (x - self._mu) / self._sigma

    def _recon_error(self, x: np.ndarray) -> np.ndarray:
        import torch

        with torch.no_grad():
            z = torch.tensor(self._standardize(x), dtype=torch.float32)
            err = ((self._net(z) - z) ** 2).mean(dim=1).numpy()
        return err

    def score(self, x: np.ndarray) -> np.ndarray:
        if self._net is None:
            return np.zeros(len(x))
        err = self._recon_error(x)
        # Rank against a stored reference sample of training errors so scores
        # are comparable across registry versions (implement sampling in
        # registry.save: keep 10k reference errors per version).
        ref = self._train_ref if self._train_ref is not None else err
        return np.array([(ref < e).mean() for e in err])

    def update(self, x: np.ndarray, y: np.ndarray) -> None:
        """No supervised online update; drift handled by scheduled refits."""
        return None
