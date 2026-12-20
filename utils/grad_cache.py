"""
Exact GradCache implementation for single-GPU large-batch contrastive training
(enables exact N=4,096 contrastive matrices on a single A100 without OOM).

How it works:
  Pass 1 (no_grad, BN running-stat tracking disabled, RNG captured per chunk):
      Forward each chunk of size `chunk_size` through the encoder to collect all
      N features Z_all.
  Contrastive step:
      Compute the full-batch contrastive loss on Z_leaf = Z_all.detach().requires_grad_()
      and proxies, then backward() to obtain exact dL/dZ and dL/dC.
  Pass 2 (with grad, RNG restored per chunk, BN running-stat tracking enabled):
      Re-forward each chunk through the encoder and backpropagate
      (z_chunk * grad_z_chunk).sum() to accumulate exact encoder gradients.
"""

from contextlib import contextmanager
from typing import Optional

import torch
import torch.nn as nn


@contextmanager
def _freeze_bn_running_stats(module: nn.Module):
    """
    Temporarily disable BatchNorm running mean/var updates while staying in
    train() mode (so batch statistics match Pass 2 identically, and running
    stats are updated only once per step during Pass 2).
    """
    saved = []
    for m in module.modules():
        if isinstance(m, nn.modules.batchnorm._BatchNorm):
            saved.append((m, m.track_running_stats))
            m.track_running_stats = False
    try:
        yield
    finally:
        for m, prev in saved:
            m.track_running_stats = prev


def _capture_rng_state(device: torch.device) -> tuple:
    cpu_state = torch.get_rng_state()
    cuda_state = (
        torch.cuda.get_rng_state(device) if device.type == "cuda" else None
    )
    return cpu_state, cuda_state


@contextmanager
def _restore_rng_state(rng_state: tuple, device: torch.device):
    cpu_state, cuda_state = rng_state
    saved_cpu = torch.get_rng_state()
    saved_cuda = (
        torch.cuda.get_rng_state(device) if device.type == "cuda" else None
    )
    torch.set_rng_state(cpu_state)
    if cuda_state is not None:
        torch.cuda.set_rng_state(cuda_state, device)
    try:
        yield
    finally:
        torch.set_rng_state(saved_cpu)
        if saved_cuda is not None:
            torch.cuda.set_rng_state(saved_cuda, device)


def grad_cache_step(
    encoder: nn.Module,
    age_proxies: nn.Module,
    criterion: nn.Module,
    images: torch.Tensor,
    age_idx: torch.Tensor,
    chunk_size: int = 256,
    amp_dtype: Optional[torch.dtype] = None,
    scaler: Optional[torch.amp.GradScaler] = None,
) -> dict[str, float]:
    """
    Perform a single exact GradCache forward + backward pass, accumulating
    gradients into `encoder` and `age_proxies`. Caller performs optimizer.step().

    Args:
        encoder: OrdConEncoder taking [B, 3, H, W] -> [B, D].
        age_proxies: AgeProxies module returning (proxies [M, D], age_values [M]).
        criterion: OrdConLoss(z_age, age_idx, proxies, age_values) -> (loss, metrics).
        images: Full mini-batch tensor of shape [N, 3, H, W] on CPU or GPU.
        age_idx: Full mini-batch proxy indices of shape [N] on GPU/device.
        chunk_size: Sub-batch size per encoder forward/backward pass.
        amp_dtype: Optional autocast dtype (e.g. torch.bfloat16 or torch.float16).
        scaler: Optional GradScaler (used with fp16; leave None for bf16/fp32).
    """
    device = next(encoder.parameters()).device
    use_amp = amp_dtype is not None and device.type == "cuda"
    n = images.shape[0]
    chunk_size = max(1, min(int(chunk_size), n))

    # --- Pass 1: Chunked no-grad forward to gather full-batch features ---
    rng_states = []
    cached_chunks = []
    with torch.no_grad(), _freeze_bn_running_stats(encoder):
        for start in range(0, n, chunk_size):
            end = min(start + chunk_size, n)
            rng_states.append(_capture_rng_state(device))
            x_chunk = images[start:end].to(device, non_blocking=True)
            with torch.amp.autocast(
                device_type=device.type, dtype=amp_dtype, enabled=use_amp
            ):
                z_chunk = encoder(x_chunk)
                if isinstance(z_chunk, tuple):
                    z_chunk = z_chunk[0]
            cached_chunks.append(z_chunk.float())

    z_all = torch.cat(cached_chunks, dim=0)  # [N, D] float32

    # --- Contrastive loss backward on full batch -> dL/dZ and dL/dC ---
    z_leaf = z_all.detach().requires_grad_(True)
    proxies, age_values = age_proxies()
    loss, metrics = criterion(z_leaf, age_idx.to(device), proxies, age_values)

    if scaler is not None:
        scaler.scale(loss).backward()
    else:
        loss.backward()

    grad_z = z_leaf.grad  # Already scaled by scaler if scaler is not None

    # --- Pass 2: Chunked grad forward & surrogate backward into encoder ---
    chunk_idx = 0
    for start in range(0, n, chunk_size):
        end = min(start + chunk_size, n)
        x_chunk = images[start:end].to(device, non_blocking=True)
        grad_chunk = grad_z[start:end]
        with _restore_rng_state(rng_states[chunk_idx], device):
            with torch.amp.autocast(
                device_type=device.type, dtype=amp_dtype, enabled=use_amp
            ):
                z_chunk = encoder(x_chunk)
                if isinstance(z_chunk, tuple):
                    z_chunk = z_chunk[0]
            surrogate = (z_chunk.float() * grad_chunk).sum()
            surrogate.backward()
        chunk_idx += 1

    return metrics
