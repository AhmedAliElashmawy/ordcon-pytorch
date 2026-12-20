"""
Learnable age (or age-group) proxies with static proxy assignment.
"""

from typing import Iterable

import torch
import torch.nn as nn
import torch.nn.functional as F


class AgeProxies(nn.Module):
    """
    Stores M learnable proxy vectors c_a in R^{feat_dim}, one per distinct
    sorted age (or age group) present in the training set.
    """

    def __init__(self, age_values: Iterable[float | int], feat_dim: int = 2048):
        super().__init__()
        sorted_ages = sorted(float(a) for a in set(age_values))
        if len(sorted_ages) < 2:
            raise ValueError("AgeProxies requires at least 2 distinct age values.")

        self.feat_dim = feat_dim
        self.register_buffer(
            "age_values", torch.tensor(sorted_ages, dtype=torch.float32)
        )
        self.proxies = nn.Parameter(torch.empty(len(sorted_ages), feat_dim))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        # Random initialization scaled cleanly onto the unit hypersphere
        nn.init.normal_(self.proxies, mean=0.0, std=0.02)
        with torch.no_grad():
            self.proxies.copy_(F.normalize(self.proxies, dim=-1))

    @property
    def num_proxies(self) -> int:
        return self.proxies.shape[0]

    def normalized(self) -> torch.Tensor:
        """Return L2-normalized proxy vectors of shape [M, feat_dim]."""
        return F.normalize(self.proxies, dim=-1, eps=1e-8)

    def forward(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns (raw_proxies [M, D], age_values [M])."""
        return self.proxies, self.age_values
