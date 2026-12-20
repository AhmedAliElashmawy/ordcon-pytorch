"""
LARS optimizer and linear-warmup cosine scheduler
for large-batch contrastive pretraining.
"""

import math
from typing import Iterable

import torch
from torch.optim import Optimizer


def build_lars_param_groups(
    named_parameters: Iterable[tuple[str, torch.nn.Parameter]],
    weight_decay: float = 1e-4,
) -> list[dict]:
    """
    Separate parameters into:
      - decay_and_adapt: conv/linear weights (ndim >= 2) -> weight decay + LARS adaptation
      - no_decay_no_adapt: biases, BatchNorm params, 1D params -> no weight decay, no LARS trust ratio
    """
    decay_params = []
    no_decay_params = []
    for name, p in named_parameters:
        if not p.requires_grad:
            continue
        if p.ndim <= 1 or name.endswith(".bias") or "bn" in name or "norm" in name:
            no_decay_params.append(p)
        else:
            decay_params.append(p)

    groups = []
    if decay_params:
        groups.append(
            {
                "params": decay_params,
                "weight_decay": weight_decay,
                "lars_exclude": False,
            }
        )
    if no_decay_params:
        groups.append(
            {"params": no_decay_params, "weight_decay": 0.0, "lars_exclude": True}
        )
    return groups


class LARS(Optimizer):
    """
    Layer-wise Adaptive Rate Scaling (LARS) with momentum.
    Follows SimCLR convention: excludes biases and normalization layers from
    weight decay and trust-ratio rescaling when group['lars_exclude'] is True.
    """

    def __init__(
        self,
        params,
        lr: float = 0.3,
        momentum: float = 0.9,
        weight_decay: float = 1e-4,
        trust_coeff: float = 0.001,
        eps: float = 1e-8,
    ):
        defaults = dict(
            lr=lr,
            momentum=momentum,
            weight_decay=weight_decay,
            trust_coeff=trust_coeff,
            eps=eps,
            lars_exclude=False,
        )
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = group["lr"]
            momentum = group["momentum"]
            weight_decay = group["weight_decay"]
            trust_coeff = group["trust_coeff"]
            eps = group["eps"]
            lars_exclude = group.get("lars_exclude", False)

            for p in group["params"]:
                if p.grad is None:
                    continue
                dp = p.grad

                if not lars_exclude:
                    if weight_decay != 0.0:
                        dp = dp.add(p, alpha=weight_decay)

                    param_norm = torch.linalg.vector_norm(p)
                    grad_norm = torch.linalg.vector_norm(dp)
                    if param_norm > 0.0 and grad_norm > 0.0:
                        local_lr = trust_coeff * param_norm / (grad_norm + eps)
                        dp = dp.mul(local_lr)

                state = self.state[p]
                if "momentum_buffer" not in state:
                    buf = state["momentum_buffer"] = torch.clone(dp).detach()
                else:
                    buf = state["momentum_buffer"]
                    buf.mul_(momentum).add_(dp)

                p.add_(buf, alpha=-lr)

        return loss


class WarmupCosineLR:
    """Linear warmup followed by cosine decay down to min_lr."""

    def __init__(
        self,
        optimizer: Optimizer,
        warmup_epochs: int,
        total_epochs: int,
        min_lr: float = 1e-6,
    ):
        self.optimizer = optimizer
        self.warmup_epochs = max(0, int(warmup_epochs))
        self.total_epochs = max(1, int(total_epochs))
        self.min_lr = float(min_lr)
        self.base_lrs = [g["lr"] for g in optimizer.param_groups]
        self.last_epoch = 0

    def step(self, epoch: int | None = None) -> float:
        if epoch is None:
            self.last_epoch += 1
            ep = self.last_epoch
        else:
            self.last_epoch = int(epoch)
            ep = self.last_epoch

        if self.warmup_epochs > 0 and ep < self.warmup_epochs:
            factor = float(ep + 1) / float(self.warmup_epochs)
        else:
            progress = (ep - self.warmup_epochs) / max(
                1, self.total_epochs - self.warmup_epochs
            )
            progress = min(1.0, max(0.0, progress))
            factor = 0.5 * (1.0 + math.cos(math.pi * progress))

        current_lr = 0.0
        for base_lr, group in zip(self.base_lrs, self.optimizer.param_groups):
            lr = self.min_lr + (base_lr - self.min_lr) * factor
            group["lr"] = lr
            current_lr = lr
        return current_lr

    def state_dict(self) -> dict:
        return {"last_epoch": self.last_epoch, "base_lrs": self.base_lrs}

    def load_state_dict(self, state: dict) -> None:
        self.last_epoch = int(state["last_epoch"])
        self.base_lrs = list(state["base_lrs"])
