"""
Order-Learning Contrastive Loss
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class OrderLearningLoss(nn.Module):
    """
    Computes L_order = L_progressive + L_regressive over a batch of features and
    learnable ordered age proxies.
    """

    def __init__(
        self,
        tau: float = 0.1,
        include_pos_in_denom: bool = True,
        eps: float = 1e-6,
    ):
        super().__init__()
        self.tau = float(tau)
        self.include_pos_in_denom = bool(include_pos_in_denom)
        self.eps = float(eps)

    @staticmethod
    def _masked_logsumexp(logits: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """
        Row-wise logsumexp over True entries of mask [N, N].
        Rows with no True entries return 0.0 safely without NaN gradients.
        """
        valid_rows = mask.any(dim=1)
        safe_mask = mask.clone()
        # Ensure invalid rows have at least one unmasked entry so logsumexp stays finite
        safe_mask[~valid_rows, 0] = True
        masked_logits = logits.masked_fill(~safe_mask, float("-inf"))
        lse = torch.logsumexp(masked_logits, dim=1)
        return torch.where(valid_rows, lse, torch.zeros_like(lse))

    def _directional_loss(
        self,
        pos_sim: torch.Tensor,
        neg_sim: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        valid_anchors = mask.any(dim=1)
        if not valid_anchors.any():
            return pos_sim.sum() * 0.0

        pos_logits = pos_sim / self.tau
        neg_logits = neg_sim / self.tau

        log_neg_sum = self._masked_logsumexp(neg_logits, mask)  # [N]

        if self.include_pos_in_denom:
            # Stable log(exp(pos) + sum_k exp(neg_k)) so q in (0, 1) and loss >= 0
            log_denom = torch.logaddexp(pos_logits, log_neg_sum.unsqueeze(1))
        else:
            log_denom = log_neg_sum.unsqueeze(1)

        neg_log_q = log_denom - pos_logits  # [N, N]
        neg_log_q = neg_log_q.masked_fill(~mask, 0.0)

        counts = mask.sum(dim=1).clamp_min(1).to(pos_logits.dtype)  # [N]
        per_anchor = neg_log_q.sum(dim=1) / counts
        return per_anchor[valid_anchors].mean()

    def forward(
        self,
        z_age: torch.Tensor,
        age_idx: torch.Tensor,
        proxies: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """
        Args:
            z_age: Age feature vectors of shape [N, D].
            age_idx: Contiguous sorted proxy indices in [0, M-1], shape [N].
            proxies: Learnable age proxies of shape [M, D].

        Returns:
            (loss_order, metrics_dict)
        """
        # Compute contrastive geometry in float32 for numerical stability under AMP
        z = F.normalize(z_age.float(), dim=-1, eps=self.eps)
        c = F.normalize(proxies.float(), dim=-1, eps=self.eps)
        age_idx = age_idx.long()

        n = z.shape[0]
        m = c.shape[0]
        if n < 2 or m < 2:
            zero = z.sum() * 0.0
            return zero, {"loss_prog": 0.0, "loss_reg": 0.0}

        eps_sq = self.eps * self.eps

        # Pairwise Euclidean norms ||z_i - z_j|| [N, N] and ||c_a - c_b|| [M, M]
        z_sq = (z * z).sum(dim=-1)
        dist_z = torch.sqrt(
            (z_sq.unsqueeze(1) + z_sq.unsqueeze(0) - 2.0 * (z @ z.T)).clamp_min(0.0)
            + eps_sq
        )

        c_sq = (c * c).sum(dim=-1)
        dist_c = torch.sqrt(
            (c_sq.unsqueeze(1) + c_sq.unsqueeze(0) - 2.0 * (c @ c.T)).clamp_min(0.0)
            + eps_sq
        )

        # Pairwise dot product v(c_{y_i}, c_{y_j})^T . v_d^{(i,j)} in O(N^2 + MN)
        # (c_{y_i} - c_{y_j})^T (z_i - z_j) = S[y_i,i] - S[y_i,j] - S[y_j,i] + S[y_j,j]
        s_cz = c @ z.T  # [M, N]
        arange_n = torch.arange(n, device=z.device)
        s_yi_zi = s_cz[age_idx, arange_n]  # [N]
        s_yi_zj = s_cz[age_idx]  # [N, N]
        num_pair = s_yi_zi.unsqueeze(1) - s_yi_zj - s_yi_zj.T + s_yi_zi.unsqueeze(0)
        denom_pair = dist_c[age_idx.unsqueeze(1), age_idx.unsqueeze(0)] * dist_z
        sim_pair = (num_pair / denom_pair).clamp(-1.0, 1.0)

        # Build backward reference directions v_b_prog[a] = v(c_a, c_{a-1}) for a>=1,
        # and boundary a=0: v(c_1, c_0) (same aging direction, zero NaNs).
        diff_prev = c[1:] - c[:-1]  # [M-1, D]
        v_b_table = torch.empty_like(c)
        v_b_table[1:] = F.normalize(diff_prev, dim=-1, eps=self.eps)
        v_b_table[0] = v_b_table[1]

        # Build forward reference directions v_f_reg[a] = v(c_a, c_{a+1}) for a<=M-2,
        # and boundary a=M-1: v(c_{M-2}, c_{M-1}) (same direction, zero NaNs).
        diff_next = c[:-1] - c[1:]  # [M-1, D]
        v_f_table = torch.empty_like(c)
        v_f_table[:-1] = F.normalize(diff_next, dim=-1, eps=self.eps)
        v_f_table[-1] = v_f_table[-2]

        # Dot products v_b^{(i)T} . v_d^{(i,k)} and v_f^{(i)T} . v_d^{(i,k)} in O(N^2 + MN)
        pb_all = v_b_table @ z.T  # [M, N]
        pb_row = pb_all[age_idx]  # [N, N]: v_b[y_i]^T z_k
        pb_diag = pb_row[arange_n, arange_n].unsqueeze(1)  # [N, 1]: v_b[y_i]^T z_i
        sim_vb = ((pb_diag - pb_row) / dist_z).clamp(-1.0, 1.0)

        pf_all = v_f_table @ z.T  # [M, N]
        pf_row = pf_all[age_idx]  # [N, N]: v_f[y_i]^T z_k
        pf_diag = pf_row[arange_n, arange_n].unsqueeze(1)  # [N, 1]: v_f[y_i]^T z_i
        sim_vf = ((pf_diag - pf_row) / dist_z).clamp(-1.0, 1.0)

        prog_mask = age_idx.unsqueeze(1) < age_idx.unsqueeze(0)
        reg_mask = age_idx.unsqueeze(1) > age_idx.unsqueeze(0)

        loss_prog = self._directional_loss(sim_pair, sim_vb, prog_mask)
        loss_reg = self._directional_loss(sim_pair, sim_vf, reg_mask)
        loss_order = loss_prog + loss_reg

        return loss_order, {
            "loss_prog": float(loss_prog.detach().item()),
            "loss_reg": float(loss_reg.detach().item()),
        }
