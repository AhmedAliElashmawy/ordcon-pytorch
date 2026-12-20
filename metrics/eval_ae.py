"""
Age Estimation Evaluation Metrics:
  - MAE: Mean Absolute Error |y_hat - y|
  - Div: Divergence of Direction Vectors, ideal value -> +1.0
"""

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader


def compute_mae(preds: torch.Tensor, targets: torch.Tensor) -> float:
    """Compute Mean Absolute Error in years."""
    return float((preds.float() - targets.float()).abs().mean().item())


@torch.no_grad()
def compute_divergence(
    features: torch.Tensor,
    ages: torch.Tensor,
    max_samples: int = 4096,
    eps: float = 1e-8,
) -> float:
    """
    Divergence of Direction Vectors:
        v_overall = (c_eldest - c_youngest) / ||c_eldest - c_youngest||
        Div = (1 / |P|) sum_{(i,j) in P} (v^{(i,j)})^T . v_overall
    where P = {(i, j) : age_i < age_j} and v^{(i,j)} = (z_j - z_i) / ||z_j - z_i||
    points from younger i toward older j (matching v_overall from youngest to eldest).

    Uses an O(N^2) dot-product formulation (no [N, N, D] tensor) and optional
    deterministic subsampling if N > max_samples.
    """
    z = F.normalize(features.float(), dim=-1, eps=eps)
    y = ages.float()

    if z.shape[0] < 2:
        return 0.0

    min_age = y.min()
    max_age = y.max()
    if (max_age - min_age).item() < 1e-6:
        return 0.0

    c_youngest = z[y == min_age].mean(dim=0)
    c_eldest = z[y == max_age].mean(dim=0)
    v_overall = c_eldest - c_youngest
    v_norm = v_overall.norm()
    if v_norm.item() < eps:
        return 0.0
    v_overall = v_overall / v_norm  # [D]

    # Deterministic subsample for large test sets so N x N fits easily in memory
    if z.shape[0] > max_samples:
        step = z.shape[0] / max_samples
        idx = torch.arange(max_samples, device=z.device)
        idx = (idx.float() * step).long().clamp_max(z.shape[0] - 1)
        z = z[idx]
        y = y[idx]

    # Pairwise norms ||z_j - z_i|| [N, N]
    z_sq = (z * z).sum(dim=-1)
    dist = torch.sqrt(
        (z_sq.unsqueeze(1) + z_sq.unsqueeze(0) - 2.0 * (z @ z.T)).clamp_min(0.0)
        + eps * eps
    )

    # Projection onto v_overall: (z_j - z_i)^T v_overall = proj[j] - proj[i]
    proj = z @ v_overall  # [N]
    num = proj.unsqueeze(0) - proj.unsqueeze(1)  # [N, N]: proj[j] - proj[i]
    dots = (num / dist).clamp(-1.0, 1.0)

    prog_mask = y.unsqueeze(1) < y.unsqueeze(0)
    n_pairs = int(prog_mask.sum().item())
    if n_pairs == 0:
        return 0.0

    return float(dots[prog_mask].mean().item())


@torch.no_grad()
def extract_ae_features(
    encoder: nn.Module,
    loader: DataLoader,
    device: torch.device,
    amp_dtype: Optional[torch.dtype] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Extract all 2048-D age features and ground-truth ages from a DataLoader."""
    encoder.eval()
    use_amp = amp_dtype is not None and device.type == "cuda"
    feats_list, ages_list = [], []

    for batch in loader:
        imgs = batch["image"]
        if isinstance(imgs, (list, tuple)):
            imgs = imgs[0]
        imgs = imgs.to(device, non_blocking=True)
        with torch.amp.autocast(
            device_type=device.type, dtype=amp_dtype, enabled=use_amp
        ):
            out = encoder(imgs)
            z_age = out[0] if isinstance(out, tuple) else out
        feats_list.append(z_age.float().cpu())
        ages_list.append(batch["age"].float().cpu())

    return torch.cat(feats_list, dim=0), torch.cat(ages_list, dim=0)


@torch.no_grad()
def evaluate_ae(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    amp_dtype: Optional[torch.dtype] = None,
) -> dict[str, float]:
    """Evaluate Stage-2 OrdConAgeEstimator and return {'mae': ..., 'div': ...}."""
    model.eval()
    use_amp = amp_dtype is not None and device.type == "cuda"
    preds_list, feats_list, ages_list = [], [], []

    for batch in loader:
        imgs = batch["image"]
        if isinstance(imgs, (list, tuple)):
            imgs = imgs[0]
        imgs = imgs.to(device, non_blocking=True)
        with torch.amp.autocast(
            device_type=device.type, dtype=amp_dtype, enabled=use_amp
        ):
            preds, z_age = model(imgs, return_features=True)
        preds_list.append(preds.float().cpu())
        feats_list.append(z_age.float().cpu())
        ages_list.append(batch["age"].float().cpu())

    preds_all = torch.cat(preds_list, dim=0)
    feats_all = torch.cat(feats_list, dim=0)
    ages_all = torch.cat(ages_list, dim=0)

    return {
        "mae": compute_mae(preds_all, ages_all),
        "div": compute_divergence(feats_all, ages_all),
    }
