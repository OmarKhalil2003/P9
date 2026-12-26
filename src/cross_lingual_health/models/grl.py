"""Gradient Reversal Layer (GRL) and Language Discriminator for adversarial debiasing."""

from __future__ import annotations

import math

import torch
import torch.nn as nn


class GradientReversalFunction(torch.autograd.Function):
    """Forward: identity. Backward: multiply incoming gradient by -lambd."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, lambd: float) -> torch.Tensor:
        ctx.lambd = float(lambd)
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        return -ctx.lambd * grad_output, None


class GradientReversalLayer(nn.Module):
    """Stateful nn.Module wrapper around GradientReversalFunction."""

    def __init__(self, lambd: float = 0.0) -> None:
        super().__init__()
        self.lambd = float(lambd)

    def set_lambda(self, lambd: float) -> None:
        self.lambd = float(lambd)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return GradientReversalFunction.apply(x, self.lambd)


class LanguageDiscriminator(nn.Module):
    """MLP language classifier attached after GRL to enforce language invariance."""

    def __init__(self, input_dim: int, hidden_dim: int = 128, dropout: float = 0.2) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def grl_lambda_schedule(
    progress: float, max_lambda: float = 0.15, gamma: float = 10.0
) -> float:
    """Smooth DANN schedule from 0 -> max_lambda as training progress goes 0 -> 1."""
    p = max(0.0, min(1.0, float(progress)))
    return float(max_lambda * (2.0 / (1.0 + math.exp(-gamma * p)) - 1.0))
