"""
Gradient Reversal Layer (GRL) and OrdCon AIFR schedule.

Important paper behavior (Section III.C & IV.B.3):
  - Epochs 1..start_epoch (<= 500): GRL passes gradients with scale = +1.0
    so the shared encoder learns age progression and identity simultaneously.
  - Epochs > start_epoch (501..1000): GRL reverses gradients with scale = -lambda_grl,
    where lambda_grl = 2 / (1 + exp(-gamma * t)) - 1, t = (epoch - 500) / 500 in [0, 1].
"""

import math

import torch
import torch.nn as nn


class _GradientScaleFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, scale: float) -> torch.Tensor:
        ctx.scale = float(scale)
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        return grad_output * ctx.scale, None


def compute_grl_lambda(
    epoch: int,
    start_epoch: int = 500,
    total_epochs: int = 1000,
    gamma: float = 10.0,
) -> float:
    """Compute positive reversal strength lambda_grl in [0, 1]."""
    if epoch <= start_epoch:
        return 0.0
    denom = max(1, total_epochs - start_epoch)
    t = min(1.0, max(0.0, (epoch - start_epoch) / denom))
    return 2.0 / (1.0 + math.exp(-gamma * t)) - 1.0


def compute_grl_scale(
    epoch: int,
    start_epoch: int = 500,
    total_epochs: int = 1000,
    gamma: float = 10.0,
) -> float:
    """
    Compute the backward gradient multiplier for the age branch in AIFR:
      - +1.0 for epoch <= start_epoch (normal joint learning)
      - -lambda_grl for epoch > start_epoch (gradual gradient reversal)
    """
    if epoch <= start_epoch:
        return 1.0
    return -compute_grl_lambda(
        epoch=epoch,
        start_epoch=start_epoch,
        total_epochs=total_epochs,
        gamma=gamma,
    )


class GradientReversalLayer(nn.Module):
    """Applies a configurable gradient multiplier during backpropagation."""

    def __init__(self, scale: float = 1.0):
        super().__init__()
        self.scale = float(scale)

    def set_scale(self, scale: float) -> None:
        self.scale = float(scale)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return _GradientScaleFn.apply(x, self.scale)
