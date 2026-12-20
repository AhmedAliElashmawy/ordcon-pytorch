"""
Soft Proxy Matching Loss
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class SoftProxyMatchingLoss(nn.Module):
    """
    Pulls each age feature toward its assigned proxy via cosine similarity while
    pushing it away from other proxies weighted by normalized absolute age difference.
    """

    def __init__(
        self,
        tau: float = 0.1,
        mode: str = "soft",
        include_pos_in_denom: bool = True,
        eps: float = 1e-6,
    ):
        super().__init__()
        if mode not in {"soft", "hard"}:
            raise ValueError(f"mode must be 'soft' or 'hard', got '{mode}'")
        self.tau = float(tau)
        self.mode = mode
        self.include_pos_in_denom = bool(include_pos_in_denom)
        self.eps = float(eps)

    def compute_weights(
        self,
        age_idx: torch.Tensor,
        age_values: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute age-difference weight matrix w(y_i, z) of shape [N, M].
        Positive entries (z == y_i) are assigned weight 1.0 (masked separately).
        """
        n = age_idx.shape[0]
        m = age_values.shape[0]
        if self.mode == "hard":
            return torch.ones((n, m), dtype=torch.float32, device=age_values.device)

        sample_ages = age_values[age_idx].unsqueeze(1)  # [N, 1]
        abs_diff = (sample_ages - age_values.unsqueeze(0)).abs()  # [N, M]
        max_diff = abs_diff.max(dim=1, keepdim=True).values.clamp_min(
            self.eps
        )  # [N, 1]
        return torch.sigmoid(abs_diff / max_diff)

    def forward(
        self,
        z_age: torch.Tensor,
        age_idx: torch.Tensor,
        proxies: torch.Tensor,
        age_values: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            z_age: Age features of shape [N, D].
            age_idx: Contiguous proxy indices in [0, M-1], shape [N].
            proxies: Learnable proxies of shape [M, D].
            age_values: Numeric age values for each proxy, shape [M].
        """
        z = F.normalize(z_age.float(), dim=-1, eps=self.eps)
        c = F.normalize(proxies.float(), dim=-1, eps=self.eps)
        age_idx = age_idx.long()
        age_values = age_values.float()

        n = z.shape[0]
        m = c.shape[0]
        if n == 0 or m < 2:
            return z.sum() * 0.0

        logits = (z @ c.T) / self.tau  # [N, M]
        arange_n = torch.arange(n, device=z.device)
        pos_logits = logits[arange_n, age_idx]  # [N]

        weights = self.compute_weights(age_idx, age_values)  # [N, M]
        neg_logits = logits + torch.log(weights.clamp_min(self.eps))

        pos_mask = F.one_hot(age_idx, num_classes=m).bool()
        neg_logits_masked = neg_logits.masked_fill(pos_mask, float("-inf"))
        log_neg_sum = torch.logsumexp(neg_logits_masked, dim=1)  # [N]

        if self.include_pos_in_denom:
            log_denom = torch.logaddexp(pos_logits, log_neg_sum)
        else:
            log_denom = log_neg_sum

        loss = (log_denom - pos_logits).mean()
        return loss
