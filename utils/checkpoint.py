"""
Atomic checkpoint save/load utilities with optional Google Drive syncing
for resilient Colab A100 training.
"""

import shutil
from pathlib import Path
from typing import Optional

import torch


def save_checkpoint(
    state: dict,
    local_path: str | Path,
    drive_dir: Optional[str | Path] = None,
) -> Path:
    """
    Atomically write checkpoint to `local_path`, then optionally copy to `drive_dir`
    so Colab disconnects never leave corrupted partial checkpoints on Drive.
    """
    local_path = Path(local_path)
    local_path.parent.mkdir(parents=True, exist_ok=True)

    tmp_path = local_path.with_suffix(local_path.suffix + ".tmp")
    torch.save(state, tmp_path)
    tmp_path.replace(local_path)

    if drive_dir is not None:
        drive_dir = Path(drive_dir)
        drive_dir.mkdir(parents=True, exist_ok=True)
        dst = drive_dir / local_path.name
        dst_tmp = dst.with_suffix(dst.suffix + ".tmp")
        shutil.copy2(local_path, dst_tmp)
        dst_tmp.replace(dst)

    return local_path


def load_checkpoint(
    ckpt_path: str | Path,
    map_location: str | torch.device = "cpu",
) -> dict:
    """Load checkpoint dict safely."""
    ckpt_path = Path(ckpt_path)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
    return torch.load(ckpt_path, map_location=map_location, weights_only=False)
