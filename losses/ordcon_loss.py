"""
Combined OrdCon Contrastive Objective:
    L_contrast = L_order + lambda * L_proxy   (lambda = 0.8)
"""

import torch
import torch.nn as nn

from .order_loss import OrderLearningLoss
from .soft_proxy_loss import SoftProxyMatchingLoss


class OrdConLoss(nn.Module):
    def __init__(
        self,
        tau: float = 0.1,
        lambda_proxy: float = 0.8,
        proxy_mode: str = "soft",
        include_pos_in_denom: bool = True,
    ):
        super().__init__()
        self.lambda_proxy = float(lambda_proxy)
        self.order_loss = OrderLearningLoss(
            tau=tau,
            include_pos_in_denom=include_pos_in_denom,
        )
        self.proxy_loss = SoftProxyMatchingLoss(
            tau=tau,
            mode=proxy_mode,
            include_pos_in_denom=include_pos_in_denom,
        )

    def forward(
        self,
        z_age: torch.Tensor,
        age_idx: torch.Tensor,
        proxies: torch.Tensor,
        age_values: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        loss_order, order_metrics = self.order_loss(z_age, age_idx, proxies)
        loss_proxy = self.proxy_loss(z_age, age_idx, proxies, age_values)
        total = loss_order + self.lambda_proxy * loss_proxy

        metrics = {
            "loss_total": float(total.detach().item()),
            "loss_order": float(loss_order.detach().item()),
            "loss_prog": order_metrics["loss_prog"],
            "loss_reg": order_metrics["loss_reg"],
            "loss_proxy": float(loss_proxy.detach().item()),
        }
        return total, metrics
