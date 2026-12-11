"""Supervised MLP with focal loss (PyTorch) — the label-consuming member.

Why focal loss: at 0.1-3% positives, cross-entropy gradients are dominated by
easy negatives; focal ((1-p)^gamma weighting) concentrates learning on hard,
rare cases. Why MLP over GBDT: incremental SGD from the delayed-label topic
is the online-learning story, and torch artifacts travel with the registry.
(Stretch: GBDT challenger via XGBoost/LightGBM for offline comparison.)
"""
from __future__ import annotations

import numpy as np


def focal_loss_ce(logits: "object", y: "object", gamma: float = 2.0, alpha: float = 0.75) -> "object":
    """Binary focal loss on raw logits (torch tensor). alpha up-weights fraud."""
    import torch
    import torch.nn.functional as F

    p = torch.sigmoid(logits)
    y = y.float()
    ce = F.binary_cross_entropy_with_logits(logits, y, reduction="none")
    p_t = p * y + (1 - p) * (1 - y)
    alpha_t = alpha * y + (1 - alpha) * (1 - y)
    return (alpha_t * (1 - p_t) ** gamma * ce).mean()


def _build_mlp(d_in: int, hidden: int = 64):
    import torch.nn as nn

    return nn.Sequential(
        nn.Linear(d_in, hidden),
        nn.BatchNorm1d(hidden),
        nn.ReLU(),
        nn.Dropout(0.1),
        nn.Linear(hidden, 16),
        nn.ReLU(),
        nn.Linear(16, 1),
    )


class FraudMLPDetector:
    name = "mlp"

    def __init__(self, version: str = "v0", hidden: int = 64, lr: float = 3e-4,
                 gamma: float = 2.0, alpha: float = 0.75, seed: int = 42) -> None:
        self.version = version
        self.hidden = hidden
        self.lr = lr
        self.gamma = gamma
        self.alpha = alpha
        self.seed = seed
        self._net = None
        self._opt = None
        self._mu: np.ndarray | None = None
        self._sigma: np.ndarray | None = None

    def fit(self, x: np.ndarray, y: np.ndarray, steps: int = 200, batch: int = 256) -> "FraudMLPDetector":
        """Offline warm-up on matured (time-ordered!) labeled window."""
        import torch

        torch.manual_seed(self.seed)
        self._mu, self._sigma = x.mean(axis=0), x.std(axis=0) + 1e-6
        z = torch.tensor((x - self._mu) / self._sigma, dtype=torch.float32)
        ty = torch.tensor(y, dtype=torch.float32).view(-1, 1)
        net = _build_mlp(x.shape[1], self.hidden)
        opt = torch.optim.AdamW(net.parameters(), lr=self.lr)
        n = len(z)
        net.train()
        for _ in range(steps):
            idx = torch.randint(0, n, (min(batch, n),))
            loss = focal_loss_ce(net(z[idx]).view(-1), ty[idx].view(-1), self.gamma, self.alpha)
            opt.zero_grad()
            loss.backward()
            opt.step()
        net.eval()
        self._net, self._opt = net, opt
        return self

    @staticmethod
    def _net_hidden(d_in: int) -> int:  # pragma: no cover - kept for symmetry
        return max(16, d_in * 4)

    def update(self, x: np.ndarray, y: np.ndarray, epochs: int = 1) -> None:
        """Incremental step from the delayed-label consumer.

        Guardrails (implement fully in Week 5): cap samples/call so one bad
        analyst batch cannot wreck the model; call only with matured labels.
        """
        if self._net is None:
            return self.fit(x, y)
        import torch

        z = torch.tensor((x - self._mu) / self._sigma, dtype=torch.float32)
        ty = torch.tensor(y, dtype=torch.float32).view(-1, 1)
        self._net.train()
        for _ in range(epochs):
            loss = focal_loss_ce(self._net(z).view(-1), ty.view(-1), self.gamma, self.alpha)
            self._opt.zero_grad()
            loss.backward()
            self._opt.step()
        self._net.eval()
        return None

    def score(self, x: np.ndarray) -> np.ndarray:
        if self._net is None:
            return np.zeros(len(x))
        import torch

        with torch.no_grad():
            z = torch.tensor((x - self._mu) / self._sigma, dtype=torch.float32)
            return torch.sigmoid(self._net(z)).view(-1).numpy()


def class_weights(fraud_rate: float) -> float:
    """Helper for tuning the focal alpha: positive weight ~ 1/prevalence,
    squashed so it never explodes at 0.03% prevalence (Paytm-style stress)."""
    return float(min(1.0 / max(fraud_rate, 1e-4), 50.0))
