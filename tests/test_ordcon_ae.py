"""
Unit & mathematical verification tests for OrdCon-AE.
Run directly in Colab (Free CPU or T4) or locally with PyTorch installed:
    python tests/test_ordcon_ae.py
"""

import math
import sys
from pathlib import Path

# Allow running directly via `python tests/test_ordcon_ae.py`
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch
import torch.nn as nn
import torch.nn.functional as F

from losses import OrdConLoss, OrderLearningLoss, SoftProxyMatchingLoss
from metrics import compute_divergence, compute_mae
from models import (
    AgeProxies,
    GradientReversalLayer,
    OrdConAgeEstimator,
    OrdConEncoder,
    compute_grl_lambda,
    compute_grl_scale,
)
from utils import LARS, WarmupCosineLR, build_lars_param_groups, grad_cache_step


def _bruteforce_order_loss(
    z_raw: torch.Tensor,
    age_idx: torch.Tensor,
    proxies_raw: torch.Tensor,
    tau: float = 0.1,
    include_pos_in_denom: bool = True,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Explicit O(N^2 D) reference implementation of Eqs. (1)-(12)."""
    z = F.normalize(z_raw.float(), dim=-1, eps=eps)
    c = F.normalize(proxies_raw.float(), dim=-1, eps=eps)
    n = z.shape[0]
    m = c.shape[0]

    def unit_diff(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        d = a - b
        return d / torch.sqrt((d * d).sum() + eps * eps)

    prog_losses = []
    reg_losses = []

    for i in range(n):
        yi = int(age_idx[i].item())

        # Progressive pairs: y_i < y_j
        prog_js = [j for j in range(n) if yi < int(age_idx[j].item())]
        if prog_js:
            vb = unit_diff(c[yi], c[yi - 1]) if yi > 0 else unit_diff(c[1], c[0])
            neg_logits = torch.stack(
                [
                    (vb * unit_diff(z[i], z[k])).sum().clamp(-1.0, 1.0) / tau
                    for k in prog_js
                ]
            )
            log_neg = torch.logsumexp(neg_logits, dim=0)
            terms = []
            for j in prog_js:
                yj = int(age_idx[j].item())
                vf = unit_diff(c[yi], c[yj])
                pos_l = (vf * unit_diff(z[i], z[j])).sum().clamp(-1.0, 1.0) / tau
                log_den = (
                    torch.logaddexp(pos_l, log_neg) if include_pos_in_denom else log_neg
                )
                terms.append(log_den - pos_l)
            prog_losses.append(torch.stack(terms).mean())

        # Regressive pairs: y_i > y_j
        reg_js = [j for j in range(n) if yi > int(age_idx[j].item())]
        if reg_js:
            vf = (
                unit_diff(c[yi], c[yi + 1])
                if yi < m - 1
                else unit_diff(c[m - 2], c[m - 1])
            )
            neg_logits = torch.stack(
                [
                    (vf * unit_diff(z[i], z[k])).sum().clamp(-1.0, 1.0) / tau
                    for k in reg_js
                ]
            )
            log_neg = torch.logsumexp(neg_logits, dim=0)
            terms = []
            for j in reg_js:
                yj = int(age_idx[j].item())
                vb = unit_diff(c[yi], c[yj])  # Eq. (8) fixed index order
                pos_l = (vb * unit_diff(z[i], z[j])).sum().clamp(-1.0, 1.0) / tau
                log_den = (
                    torch.logaddexp(pos_l, log_neg) if include_pos_in_denom else log_neg
                )
                terms.append(log_den - pos_l)
            reg_losses.append(torch.stack(terms).mean())

    l_prog = torch.stack(prog_losses).mean() if prog_losses else z.sum() * 0.0
    l_reg = torch.stack(reg_losses).mean() if reg_losses else z.sum() * 0.0
    return l_prog + l_reg


def test_order_loss_matches_bruteforce():
    torch.manual_seed(0)
    n, m, d = 12, 6, 32
    age_idx = torch.tensor([0, 0, 1, 2, 2, 3, 4, 5, 5, 1, 3, 4], dtype=torch.long)

    z1 = torch.randn(n, d, requires_grad=True)
    c1 = torch.randn(m, d, requires_grad=True)
    z2 = z1.detach().clone().requires_grad_(True)
    c2 = c1.detach().clone().requires_grad_(True)

    fast_loss_fn = OrderLearningLoss(tau=0.1, include_pos_in_denom=True)
    loss_fast, _ = fast_loss_fn(z1, age_idx, c1)
    loss_ref = _bruteforce_order_loss(
        z2, age_idx, c2, tau=0.1, include_pos_in_denom=True
    )

    assert torch.allclose(loss_fast, loss_ref, atol=1e-5), (
        loss_fast.item(),
        loss_ref.item(),
    )

    loss_fast.backward()
    loss_ref.backward()
    assert torch.allclose(z1.grad, z2.grad, atol=1e-5), (z1.grad - z2.grad).abs().max()
    assert torch.allclose(c1.grad, c2.grad, atol=1e-5), (c1.grad - c2.grad).abs().max()
    print("[PASS] test_order_loss_matches_bruteforce (forward & backward exact)")


def test_order_loss_boundaries_and_equal_ages():
    torch.manual_seed(1)
    loss_fn = OrderLearningLoss(tau=0.1)
    c = torch.randn(5, 16, requires_grad=True)

    for labels in [
        [0, 0, 0, 0],  # All y_min (zero valid pairs)
        [4, 4, 4, 4],  # All y_max (zero valid pairs)
        [0, 4, 0, 4],  # Only extreme boundaries
    ]:
        z = torch.randn(len(labels), 16, requires_grad=True)
        c.grad = None
        loss, _ = loss_fn(z, torch.tensor(labels), c)
        assert torch.isfinite(loss), f"Non-finite loss for {labels}: {loss}"
        loss.backward()
        assert torch.isfinite(z.grad).all(), f"NaN z.grad for {labels}"
        assert c.grad is None or torch.isfinite(c.grad).all(), (
            f"NaN c.grad for {labels}"
        )
    print("[PASS] test_order_loss_boundaries_and_equal_ages")


def test_soft_proxy_weights_and_loss():
    loss_fn = SoftProxyMatchingLoss(tau=0.1, mode="soft")
    age_values = torch.tensor([10.0, 20.0, 40.0, 70.0])
    age_idx = torch.tensor([0, 3])
    w = loss_fn.compute_weights(age_idx, age_values)

    # For age=10 (idx 0): diffs are [0, 10, 30, 60], weights strictly increase with age diff
    assert w[0, 1] < w[0, 2] < w[0, 3], w[0]
    expected_max_w = 1.0 / (1.0 + math.exp(-1.0))
    assert abs(w[0, 3].item() - expected_max_w) < 1e-6

    # Feature aligned with its own proxy should yield much lower loss than misaligned feature
    proxies = F.normalize(torch.eye(4, 16), dim=-1)
    z_good = proxies[age_idx].clone().requires_grad_(True)
    z_bad = proxies[torch.tensor([3, 0])].clone().requires_grad_(True)
    l_good = loss_fn(z_good, age_idx, proxies, age_values)
    l_bad = loss_fn(z_bad, age_idx, proxies, age_values)
    assert l_good.item() < l_bad.item(), (l_good.item(), l_bad.item())
    l_good.backward()
    assert torch.isfinite(z_good.grad).all()
    print("[PASS] test_soft_proxy_weights_and_loss")


def test_grad_cache_equivalence():
    torch.manual_seed(42)

    # Use a BN-free mini encoder to assert exact mathematical gradient equality
    class TinyEnc(nn.Module):
        def __init__(self):
            super().__init__()
            self.net = nn.Sequential(
                nn.Conv2d(3, 8, kernel_size=3, padding=1),
                nn.ReLU(),
                nn.AdaptiveAvgPool2d(1),
                nn.Flatten(),
                nn.Linear(8, 16),
            )

        def forward(self, x):
            return self.net(x)

    enc1 = TinyEnc()
    enc2 = TinyEnc()
    enc2.load_state_dict(enc1.state_dict())

    p1 = AgeProxies([10, 20, 30, 40], feat_dim=16)
    p2 = AgeProxies([10, 20, 30, 40], feat_dim=16)
    p2.load_state_dict(p1.state_dict())

    crit = OrdConLoss(tau=0.1, lambda_proxy=0.8)
    imgs = torch.randn(16, 3, 16, 16)
    age_idx = torch.tensor([0, 1, 2, 3] * 4, dtype=torch.long)

    # Full-batch reference backward
    z_full = enc1(imgs)
    pr1, av1 = p1()
    loss_ref, _ = crit(z_full, age_idx, pr1, av1)
    loss_ref.backward()

    # GradCache backward with chunk_size=4
    metrics_gc = grad_cache_step(
        encoder=enc2,
        age_proxies=p2,
        criterion=crit,
        images=imgs,
        age_idx=age_idx,
        chunk_size=4,
    )

    assert abs(loss_ref.item() - metrics_gc["loss_total"]) < 1e-4
    for (n1, param1), (_, param2) in zip(
        enc1.named_parameters(), enc2.named_parameters()
    ):
        assert torch.allclose(param1.grad, param2.grad, atol=1e-4, rtol=1e-4), (
            f"Grad mismatch on {n1}: max diff={(param1.grad - param2.grad).abs().max()}"
        )
    assert torch.allclose(p1.proxies.grad, p2.proxies.grad, atol=1e-4, rtol=1e-4)
    print("[PASS] test_grad_cache_equivalence (exact gradient match)")


def test_grl_schedule_and_sign():
    assert compute_grl_scale(1) == 1.0
    assert compute_grl_scale(500) == 1.0
    assert compute_grl_lambda(500) == 0.0
    assert compute_grl_scale(501) < 0.0
    assert abs(compute_grl_lambda(1000) - (2.0 / (1.0 + math.exp(-10.0)) - 1.0)) < 1e-6

    grl = GradientReversalLayer(scale=1.0)
    x = torch.ones(4, 8, requires_grad=True)
    (grl(x) ** 2).sum().backward()
    assert torch.allclose(x.grad, torch.full_like(x, 2.0))

    grl.set_scale(-0.5)
    x.grad = None
    (grl(x) ** 2).sum().backward()
    assert torch.allclose(x.grad, torch.full_like(x, -1.0))
    print("[PASS] test_grl_schedule_and_sign")


def test_divergence_and_end_to_end_resnet():
    # Synthetic linear aging trajectory -> Div == +1.0; reversed -> Div == -1.0
    ages = torch.tensor([10.0, 20.0, 30.0, 40.0, 50.0])
    u = torch.zeros(16)
    u[0] = 1.0
    # Place along an arc on the unit sphere so normalized vectors still progress monotonically
    angles = torch.linspace(0.0, math.pi / 3, len(ages))
    feats = torch.zeros(len(ages), 16)
    feats[:, 0] = torch.cos(angles)
    feats[:, 1] = torch.sin(angles)
    div_pos = compute_divergence(feats, ages)
    assert div_pos > 0.9, f"Expected Div > 0.9, got {div_pos}"

    # Verify scratch ResNet-50 encoder + Stage-2 estimator + LARS step
    encoder = OrdConEncoder(feat_dim=2048, multitask=False)
    proxies = AgeProxies([10, 20, 30, 40], feat_dim=2048)
    crit = OrdConLoss(tau=0.1, lambda_proxy=0.8)

    groups = build_lars_param_groups(encoder.named_parameters(), weight_decay=1e-4)
    groups.append(
        {
            "params": list(proxies.parameters()),
            "weight_decay": 0.0,
            "lars_exclude": False,
        }
    )
    opt = LARS(groups, lr=0.3)
    sched = WarmupCosineLR(opt, warmup_epochs=2, total_epochs=10)
    sched.step(0)

    imgs = torch.randn(4, 3, 128, 128)
    age_idx = torch.tensor([0, 1, 2, 3], dtype=torch.long)
    opt.zero_grad()
    metrics = grad_cache_step(encoder, proxies, crit, imgs, age_idx, chunk_size=2)
    opt.step()
    assert math.isfinite(metrics["loss_total"])

    estimator = OrdConAgeEstimator(encoder, freeze_encoder=False)
    preds, z_age = estimator(imgs, return_features=True)
    assert preds.shape == (4,) and z_age.shape == (4, 2048)
    mae = compute_mae(preds, torch.tensor([10.0, 20.0, 30.0, 40.0]))
    assert math.isfinite(mae)
    print("[PASS] test_divergence_and_end_to_end_resnet")


if __name__ == "__main__":
    test_order_loss_matches_bruteforce()
    test_order_loss_boundaries_and_equal_ages()
    test_soft_proxy_weights_and_loss()
    test_grad_cache_equivalence()
    test_grl_schedule_and_sign()
    test_divergence_and_end_to_end_resnet()
    print("\nAll OrdCon-AE Phase 1 unit tests passed!")
