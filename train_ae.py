"""
OrdCon Age Estimation (AE) Training & Evaluation Script
-------------------------------------------------------
Two-stage paper-faithful training pipeline (OrdCon Sections III & IV.B.3):
  Stage 1 (--stage pretrain):
      400-epoch Order-Enhanced Contrastive pretraining from scratch ResNet-50
      using L_order + 0.8 * L_proxy, LARS optimizer, and optional GradCache.
  Stage 2 (--stage finetune):
      Adds Linear(2048, 1) on top of the pretrained age feature and fine-tunes
      with SGD (batch size 512) and L1 loss (Eq. 18). Evaluates MAE & Div on
      homogeneous test split and optional cross-dataset target (e.g. FG-NET).
  Combined (--stage both):
      Runs Stage 1 followed immediately by Stage 2.

Usage:
    python train_ae.py --config configs/ae_sanity.yaml --stage both
    python train_ae.py --config configs/ae_utkface.yaml --stage pretrain --resume auto
"""

import argparse
import json
import random
import time
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import yaml
from torch.utils.data import DataLoader
from tqdm import tqdm

from data import OrdConDataset, get_eval_transforms, get_train_transforms
from losses import OrdConLoss
from metrics import compute_divergence, evaluate_ae, extract_ae_features
from models import AgeProxies, OrdConAgeEstimator, OrdConEncoder
from utils import (
    LARS,
    WarmupCosineLR,
    build_lars_param_groups,
    grad_cache_step,
    load_checkpoint,
    save_checkpoint,
)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def resolve_amp(amp_mode: str, device: torch.device):
    """Return (amp_dtype, scaler_or_none) appropriate for the hardware."""
    if device.type != "cuda" or amp_mode == "none":
        return None, None
    if amp_mode == "auto":
        # Use native BF16 only on Ampere+ (A100/H100, sm >= 8.0); use fast FP16 on T4 (sm 7.5)
        major, _ = torch.cuda.get_device_capability(device)
        if major >= 8 and torch.cuda.is_bf16_supported():
            return torch.bfloat16, None
        return torch.float16, torch.amp.GradScaler("cuda")
    if amp_mode == "bf16":
        return torch.bfloat16, None
    if amp_mode == "fp16":
        return torch.float16, torch.amp.GradScaler("cuda")
    raise ValueError(f"Unsupported amp mode: {amp_mode}")


def resolve_resume_path(
    resume_arg: Optional[str],
    local_dir: Path,
    drive_ckpt_dir: Optional[Path],
    filename: str,
) -> Optional[Path]:
    if not resume_arg or str(resume_arg).lower() == "none":
        return None
    if resume_arg != "auto":
        p = Path(resume_arg)
        return p if p.exists() else None
    for d in [local_dir, drive_ckpt_dir]:
        if d is not None and (Path(d) / filename).exists():
            return Path(d) / filename
    return None


def make_loader(
    dataset: OrdConDataset,
    batch_size: int,
    shuffle: bool,
    num_workers: int,
    drop_last: bool,
    pin_memory: bool,
) -> DataLoader:
    effective_bs = min(batch_size, len(dataset))
    return DataLoader(
        dataset,
        batch_size=effective_bs,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=drop_last and len(dataset) >= effective_bs,
        persistent_workers=num_workers > 0,
    )


def run_pretrain(cfg: dict, device: torch.device, resume_arg: Optional[str]) -> Path:
    data_cfg = cfg["data"]
    pt_cfg = cfg["pretrain"]
    loss_cfg = cfg["loss"]
    out_cfg = cfg["output"]

    local_dir = Path(out_cfg["local_dir"])
    local_dir.mkdir(parents=True, exist_ok=True)
    drive_dir = (
        Path(out_cfg["drive_ckpt_dir"]) if out_cfg.get("drive_ckpt_dir") else None
    )

    amp_dtype, scaler = resolve_amp(cfg.get("amp", "auto"), device)
    pin_mem = device.type == "cuda"

    train_tf = get_train_transforms(
        img_size=data_cfg["img_size"],
        crop_scale=tuple(data_cfg["crop_scale"]),
        color_jitter=tuple(data_cfg["color_jitter"]),
        jitter_prob=data_cfg["jitter_prob"],
        two_crop=pt_cfg["two_crop"],
    )
    eval_tf = get_eval_transforms(img_size=data_cfg["img_size"])

    train_ds = OrdConDataset(
        root_dir=data_cfg["train_dir"],
        split="train",
        transform=train_tf,
        only_aligned=data_cfg.get("only_aligned", False),
        subset_size=data_cfg.get("subset_size"),
        seed=cfg["seed"],
    )
    val_ds = OrdConDataset(
        root_dir=data_cfg["train_dir"],
        split="val" if data_cfg.get("subset_size") is None else "train",
        transform=eval_tf,
        age_vocab=train_ds.age_vocab,
        only_aligned=data_cfg.get("only_aligned", False),
        subset_size=data_cfg.get("subset_size"),
        seed=cfg["seed"],
    )

    train_loader = make_loader(
        train_ds,
        batch_size=pt_cfg["batch_size"],
        shuffle=True,
        num_workers=data_cfg["num_workers"],
        drop_last=True,
        pin_memory=pin_mem,
    )
    val_loader = make_loader(
        val_ds,
        batch_size=min(512, len(val_ds)),
        shuffle=False,
        num_workers=data_cfg["num_workers"],
        drop_last=False,
        pin_memory=pin_mem,
    )

    feat_dim = cfg["model"]["feat_dim"]
    encoder = OrdConEncoder(feat_dim=feat_dim, multitask=False).to(device)
    age_proxies = AgeProxies(train_ds.age_vocab, feat_dim=feat_dim).to(device)
    criterion = OrdConLoss(
        tau=loss_cfg["tau"],
        lambda_proxy=loss_cfg["lambda_proxy"],
        proxy_mode=loss_cfg.get("proxy_mode", "soft"),
        include_pos_in_denom=loss_cfg.get("include_pos_in_denom", True),
    ).to(device)

    param_groups = build_lars_param_groups(
        encoder.named_parameters(), weight_decay=pt_cfg["weight_decay"]
    )
    # Keep proxies under LARS trust-ratio scaling with zero weight decay
    param_groups.append(
        {
            "params": list(age_proxies.parameters()),
            "weight_decay": 0.0,
            "lars_exclude": False,
        }
    )
    optimizer = LARS(
        param_groups,
        lr=pt_cfg["lr"],
        momentum=pt_cfg["momentum"],
        weight_decay=pt_cfg["weight_decay"],
        trust_coeff=pt_cfg.get("trust_coeff", 0.001),
    )
    scheduler = WarmupCosineLR(
        optimizer,
        warmup_epochs=pt_cfg["warmup_epochs"],
        total_epochs=pt_cfg["epochs"],
        min_lr=pt_cfg.get("min_lr", 1e-5),
    )

    start_epoch = 0
    best_div = -1.0
    resume_path = resolve_resume_path(
        resume_arg, local_dir, drive_dir, "pretrain_latest.pt"
    )
    if resume_path is not None:
        print(f"[Pretrain] Resuming from {resume_path}")
        ckpt = load_checkpoint(resume_path, map_location=device)
        encoder.load_state_dict(ckpt["encoder"])
        age_proxies.load_state_dict(ckpt["age_proxies"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
        if scaler is not None and ckpt.get("scaler") is not None:
            scaler.load_state_dict(ckpt["scaler"])
        start_epoch = int(ckpt["epoch"]) + 1
        best_div = float(ckpt.get("best_div", -1.0))

    effective_views = pt_cfg["batch_size"] * (2 if pt_cfg["two_crop"] else 1)
    print(
        f"[Pretrain] train={len(train_ds)} imgs | proxies={age_proxies.num_proxies} "
        f"| bs={pt_cfg['batch_size']} ({effective_views} views) "
        f"| grad_cache={pt_cfg['use_grad_cache']} (chunk={pt_cfg['chunk_size']}) "
        f"| amp={amp_dtype} | epochs={pt_cfg['epochs']}"
    )

    use_amp = amp_dtype is not None and device.type == "cuda"
    history = []

    for epoch in range(start_epoch, pt_cfg["epochs"]):
        t0 = time.time()
        lr = scheduler.step(epoch)
        encoder.train()
        age_proxies.train()

        sums = {
            "loss_total": 0.0,
            "loss_order": 0.0,
            "loss_prog": 0.0,
            "loss_reg": 0.0,
            "loss_proxy": 0.0,
        }
        steps = 0

        pbar = tqdm(
            train_loader,
            desc=f"Pretrain Ep {epoch + 1:03d}/{pt_cfg['epochs']}",
            leave=False,
        )
        for batch in pbar:
            imgs = batch["image"]
            age_idx = batch["age_idx"]
            if isinstance(imgs, (list, tuple)):
                imgs = torch.cat([imgs[0], imgs[1]], dim=0)
                age_idx = torch.cat([age_idx, age_idx], dim=0)

            optimizer.zero_grad(set_to_none=True)

            if pt_cfg["use_grad_cache"] and imgs.shape[0] > pt_cfg["chunk_size"]:
                metrics = grad_cache_step(
                    encoder=encoder,
                    age_proxies=age_proxies,
                    criterion=criterion,
                    images=imgs,
                    age_idx=age_idx,
                    chunk_size=pt_cfg["chunk_size"],
                    amp_dtype=amp_dtype,
                    scaler=scaler,
                )
            else:
                imgs_dev = imgs.to(device, non_blocking=True)
                age_idx_dev = age_idx.to(device, non_blocking=True)
                with torch.amp.autocast(
                    device_type=device.type, dtype=amp_dtype, enabled=use_amp
                ):
                    z_age = encoder(imgs_dev)
                proxies, age_values = age_proxies()
                loss, metrics = criterion(z_age, age_idx_dev, proxies, age_values)
                if scaler is not None:
                    scaler.scale(loss).backward()
                else:
                    loss.backward()

            if scaler is not None:
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()

            for k in sums:
                sums[k] += metrics[k]
            steps += 1
            pbar.set_postfix(
                tot=f"{metrics['loss_total']:.3f}",
                ord=f"{metrics['loss_order']:.3f}",
                prx=f"{metrics['loss_proxy']:.3f}",
            )

        avg = {k: v / max(1, steps) for k, v in sums.items()}
        val_div = None
        if ((epoch + 1) % pt_cfg["eval_every"] == 0) or (epoch + 1 == pt_cfg["epochs"]):
            val_feats, val_ages = extract_ae_features(
                encoder, val_loader, device, amp_dtype
            )
            val_div = compute_divergence(val_feats, val_ages)

        dt = time.time() - t0
        div_str = f" | val_div={val_div:.4f}" if val_div is not None else ""
        print(
            f"[Pretrain Ep {epoch + 1:03d}/{pt_cfg['epochs']}] "
            f"lr={lr:.5f} | loss={avg['loss_total']:.4f} "
            f"(order={avg['loss_order']:.4f} [p={avg['loss_prog']:.3f}, r={avg['loss_reg']:.3f}], "
            f"proxy={avg['loss_proxy']:.4f}){div_str} | {dt:.1f}s"
        )
        history.append({"epoch": epoch + 1, "lr": lr, **avg, "val_div": val_div})

        state = {
            "stage": "pretrain",
            "epoch": epoch,
            "encoder": encoder.state_dict(),
            "age_proxies": age_proxies.state_dict(),
            "age_vocab": train_ds.age_vocab,
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "scaler": scaler.state_dict() if scaler is not None else None,
            "best_div": max(best_div, val_div) if val_div is not None else best_div,
            "config": cfg,
        }

        if val_div is not None and val_div > best_div:
            best_div = val_div
            save_checkpoint(state, local_dir / "pretrain_best_div.pt", drive_dir)

        if ((epoch + 1) % pt_cfg["save_every"] == 0) or (epoch + 1 == pt_cfg["epochs"]):
            save_checkpoint(state, local_dir / "pretrain_latest.pt", drive_dir)
            save_checkpoint(
                state, local_dir / f"pretrain_ep{epoch + 1:04d}.pt", drive_dir
            )

    with open(local_dir / "pretrain_history.json", "w") as f:
        json.dump(history, f, indent=2)

    final_ckpt = local_dir / "pretrain_latest.pt"
    if not final_ckpt.exists():
        save_checkpoint(state, final_ckpt, drive_dir)
    return final_ckpt


def run_finetune(
    cfg: dict,
    device: torch.device,
    pretrained_ckpt: Optional[Path],
    resume_arg: Optional[str],
) -> dict:
    data_cfg = cfg["data"]
    ft_cfg = cfg["finetune"]
    out_cfg = cfg["output"]

    local_dir = Path(out_cfg["local_dir"])
    local_dir.mkdir(parents=True, exist_ok=True)
    drive_dir = (
        Path(out_cfg["drive_ckpt_dir"]) if out_cfg.get("drive_ckpt_dir") else None
    )

    amp_dtype, scaler = resolve_amp(cfg.get("amp", "auto"), device)
    use_amp = amp_dtype is not None and device.type == "cuda"
    pin_mem = device.type == "cuda"

    train_tf = get_train_transforms(
        img_size=data_cfg["img_size"],
        crop_scale=tuple(data_cfg["crop_scale"]),
        color_jitter=tuple(data_cfg["color_jitter"]),
        jitter_prob=data_cfg["jitter_prob"],
        two_crop=False,
    )
    eval_tf = get_eval_transforms(img_size=data_cfg["img_size"])

    train_ds = OrdConDataset(
        root_dir=data_cfg["train_dir"],
        split="train",
        transform=train_tf,
        only_aligned=data_cfg.get("only_aligned", False),
        subset_size=data_cfg.get("subset_size"),
        seed=cfg["seed"],
    )
    val_ds = OrdConDataset(
        root_dir=data_cfg["train_dir"],
        split="val" if data_cfg.get("subset_size") is None else "train",
        transform=eval_tf,
        age_vocab=train_ds.age_vocab,
        only_aligned=data_cfg.get("only_aligned", False),
        subset_size=data_cfg.get("subset_size"),
        seed=cfg["seed"],
    )
    test_ds = OrdConDataset(
        root_dir=data_cfg["train_dir"],
        split="test" if data_cfg.get("subset_size") is None else "train",
        transform=eval_tf,
        age_vocab=train_ds.age_vocab,
        only_aligned=data_cfg.get("only_aligned", False),
        subset_size=data_cfg.get("subset_size"),
        seed=cfg["seed"],
    )

    train_loader = make_loader(
        train_ds,
        batch_size=ft_cfg["batch_size"],
        shuffle=True,
        num_workers=data_cfg["num_workers"],
        drop_last=False,
        pin_memory=pin_mem,
    )
    val_loader = make_loader(
        val_ds,
        batch_size=min(512, len(val_ds)),
        shuffle=False,
        num_workers=data_cfg["num_workers"],
        drop_last=False,
        pin_memory=pin_mem,
    )
    test_loader = make_loader(
        test_ds,
        batch_size=min(512, len(test_ds)),
        shuffle=False,
        num_workers=data_cfg["num_workers"],
        drop_last=False,
        pin_memory=pin_mem,
    )

    feat_dim = cfg["model"]["feat_dim"]
    encoder = OrdConEncoder(feat_dim=feat_dim, multitask=False)

    if pretrained_ckpt is not None and pretrained_ckpt.exists():
        print(f"[Finetune] Loading pretrained encoder from {pretrained_ckpt}")
        pt_state = load_checkpoint(pretrained_ckpt, map_location="cpu")
        encoder.load_state_dict(pt_state["encoder"])
    else:
        print(
            "[Finetune] Warning: no pretrained checkpoint provided; training from scratch."
        )

    mean_train_age = float(np.mean(train_ds.ages))
    model = OrdConAgeEstimator(
        encoder=encoder,
        freeze_encoder=ft_cfg.get("freeze_encoder", False),
        normalize_features=ft_cfg.get("normalize_features", True),
        init_bias=mean_train_age,
    ).to(device)

    # Paper Eq. (18): L1 regression loss with SGD (Section IV.B.3)
    criterion = nn.L1Loss()
    head_lr = float(ft_cfg.get("head_lr", ft_cfg["lr"]))
    encoder_params = [p for p in model.encoder.parameters() if p.requires_grad]
    head_params = [p for p in model.regressor.parameters() if p.requires_grad]
    param_groups = []
    if encoder_params:
        param_groups.append({"params": encoder_params, "lr": ft_cfg["lr"]})
    if head_params:
        param_groups.append({"params": head_params, "lr": head_lr})
    trainable_params = encoder_params + head_params

    optimizer = torch.optim.SGD(
        param_groups,
        lr=ft_cfg["lr"],
        momentum=ft_cfg["momentum"],
        weight_decay=ft_cfg["weight_decay"],
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=max(1, ft_cfg["epochs"]),
        eta_min=ft_cfg.get("min_lr", 1e-5),
    )

    start_epoch = 0
    best_mae = float("inf")
    resume_path = resolve_resume_path(
        resume_arg, local_dir, drive_dir, "finetune_latest.pt"
    )
    if resume_path is not None:
        print(f"[Finetune] Resuming from {resume_path}")
        ckpt = load_checkpoint(resume_path, map_location=device)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
        if scaler is not None and ckpt.get("scaler") is not None:
            scaler.load_state_dict(ckpt["scaler"])
        start_epoch = int(ckpt["epoch"]) + 1
        best_mae = float(ckpt.get("best_mae", float("inf")))

    print(
        f"[Finetune] train={len(train_ds)} | val={len(val_ds)} | test={len(test_ds)} "
        f"| bs={ft_cfg['batch_size']} | freeze_encoder={ft_cfg.get('freeze_encoder', False)} "
        f"| epochs={ft_cfg['epochs']}"
    )

    history = []
    for epoch in range(start_epoch, ft_cfg["epochs"]):
        t0 = time.time()
        model.train()
        total_loss = 0.0
        n_samples = 0

        for batch in train_loader:
            imgs = batch["image"].to(device, non_blocking=True)
            ages = batch["age"].float().to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(
                device_type=device.type, dtype=amp_dtype, enabled=use_amp
            ):
                preds = model(imgs)
                loss = criterion(preds.float(), ages)

            grad_clip = ft_cfg.get("grad_clip", 5.0)
            if scaler is not None:
                scaler.scale(loss).backward()
                if grad_clip and grad_clip > 0:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(trainable_params, grad_clip)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                if grad_clip and grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(trainable_params, grad_clip)
                optimizer.step()

            bs = imgs.shape[0]
            total_loss += float(loss.detach().item()) * bs
            n_samples += bs

        scheduler.step()
        train_mae = total_loss / max(1, n_samples)

        val_metrics = None
        if ((epoch + 1) % ft_cfg.get("eval_every", 1) == 0) or (
            epoch + 1 == ft_cfg["epochs"]
        ):
            val_metrics = evaluate_ae(model, val_loader, device, amp_dtype)

        dt = time.time() - t0
        cur_lr = optimizer.param_groups[0]["lr"]
        val_str = (
            f" | val_mae={val_metrics['mae']:.3f} | val_div={val_metrics['div']:.4f}"
            if val_metrics
            else ""
        )
        print(
            f"[Finetune Ep {epoch + 1:03d}/{ft_cfg['epochs']}] "
            f"lr={cur_lr:.5f} | train_l1={train_mae:.3f}{val_str} | {dt:.1f}s"
        )
        history.append(
            {
                "epoch": epoch + 1,
                "lr": cur_lr,
                "train_mae": train_mae,
                "val_mae": val_metrics["mae"] if val_metrics else None,
                "val_div": val_metrics["div"] if val_metrics else None,
            }
        )

        state = {
            "stage": "finetune",
            "epoch": epoch,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "scaler": scaler.state_dict() if scaler is not None else None,
            "best_mae": min(best_mae, val_metrics["mae"]) if val_metrics else best_mae,
            "config": cfg,
        }
        if val_metrics is not None and val_metrics["mae"] < best_mae:
            best_mae = val_metrics["mae"]
            save_checkpoint(state, local_dir / "finetune_best_mae.pt", drive_dir)

        if ((epoch + 1) % 20 == 0) or (epoch + 1 == ft_cfg["epochs"]):
            save_checkpoint(state, local_dir / "finetune_latest.pt", drive_dir)

    # Final evaluation using best validation MAE checkpoint
    best_path = local_dir / "finetune_best_mae.pt"
    if best_path.exists():
        best_state = load_checkpoint(best_path, map_location=device)
        model.load_state_dict(best_state["model"])

    test_metrics = evaluate_ae(model, test_loader, device, amp_dtype)
    results = {
        "experiment": cfg["experiment_name"],
        "best_val_mae": best_mae,
        "homogeneous_test": test_metrics,
        "cross_dataset_eval": None,
    }
    print(
        f"\n[Test Homogeneous] MAE={test_metrics['mae']:.3f} | Div={test_metrics['div']:.4f}"
    )

    cross_dir = data_cfg.get("cross_eval_dir")
    if cross_dir and Path(cross_dir).exists():
        cross_ds = OrdConDataset(
            root_dir=cross_dir,
            split="all",  # Paper Section IV.C.2: entire dataset used for cross-dataset test
            transform=eval_tf,
            age_vocab=train_ds.age_vocab,
        )
        cross_loader = make_loader(
            cross_ds,
            batch_size=min(512, len(cross_ds)),
            shuffle=False,
            num_workers=data_cfg["num_workers"],
            drop_last=False,
            pin_memory=pin_mem,
        )
        cross_metrics = evaluate_ae(model, cross_loader, device, amp_dtype)
        results["cross_dataset_eval"] = {
            "target_dir": str(cross_dir),
            "num_samples": len(cross_ds),
            **cross_metrics,
        }
        print(
            f"[Test Cross-Dataset -> {Path(cross_dir).name}] "
            f"MAE={cross_metrics['mae']:.3f} | Div={cross_metrics['div']:.4f}"
        )

    with open(local_dir / "finetune_history.json", "w") as f:
        json.dump(history, f, indent=2)
    with open(local_dir / "results.json", "w") as f:
        json.dump(results, f, indent=2)
    if drive_dir is not None:
        drive_dir.mkdir(parents=True, exist_ok=True)
        with open(drive_dir / "results.json", "w") as f:
            json.dump(results, f, indent=2)

    return results


def parse_args():
    parser = argparse.ArgumentParser(description="Train and evaluate OrdCon-AE.")
    parser.add_argument(
        "--config", required=True, type=str, help="Path to YAML config."
    )
    parser.add_argument(
        "--stage",
        default="both",
        choices=["pretrain", "finetune", "both"],
        help="Which training stage to run.",
    )
    parser.add_argument(
        "--train_dir", type=str, default=None, help="Override data.train_dir."
    )
    parser.add_argument(
        "--cross_eval_dir", type=str, default=None, help="Override data.cross_eval_dir."
    )
    parser.add_argument(
        "--output_dir", type=str, default=None, help="Override output.local_dir."
    )
    parser.add_argument(
        "--drive_ckpt_dir",
        type=str,
        default=None,
        help="Override output.drive_ckpt_dir.",
    )
    parser.add_argument(
        "--pretrained_ckpt",
        type=str,
        default=None,
        help="Pretrained checkpoint for finetune.",
    )
    parser.add_argument(
        "--resume", type=str, default=None, help="Checkpoint path or 'auto'."
    )
    parser.add_argument(
        "--epochs", type=int, default=None, help="Override epochs for active stage."
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=None,
        help="Override batch_size for active stage.",
    )
    parser.add_argument(
        "--chunk_size", type=int, default=None, help="Override pretrain.chunk_size."
    )
    parser.add_argument(
        "--num_workers", type=int, default=None, help="Override data.num_workers."
    )
    parser.add_argument(
        "--subset_size", type=int, default=None, help="Override data.subset_size."
    )
    parser.add_argument(
        "--freeze_encoder",
        action="store_true",
        help="Freeze pretrained encoder during Stage-2 fine-tuning (linear probe).",
    )
    parser.add_argument(
        "--lr", type=float, default=None, help="Override lr for active stage."
    )
    parser.add_argument(
        "--head_lr",
        type=float,
        default=None,
        help="Override finetune.head_lr for Stage-2 regression head.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    with open(args.config, "r") as f:
        cfg = yaml.safe_load(f)

    if args.train_dir is not None:
        cfg["data"]["train_dir"] = args.train_dir
    if args.cross_eval_dir is not None:
        cfg["data"]["cross_eval_dir"] = args.cross_eval_dir
    if args.output_dir is not None:
        cfg["output"]["local_dir"] = args.output_dir
    if args.drive_ckpt_dir is not None:
        cfg["output"]["drive_ckpt_dir"] = args.drive_ckpt_dir
    if args.subset_size is not None:
        cfg["data"]["subset_size"] = args.subset_size
    if args.chunk_size is not None:
        cfg["pretrain"]["chunk_size"] = args.chunk_size
    if args.num_workers is not None:
        cfg["data"]["num_workers"] = args.num_workers
    if args.epochs is not None:
        if args.stage == "finetune":
            cfg["finetune"]["epochs"] = args.epochs
        else:
            cfg["pretrain"]["epochs"] = args.epochs
    if args.batch_size is not None:
        if args.stage == "finetune":
            cfg["finetune"]["batch_size"] = args.batch_size
        else:
            cfg["pretrain"]["batch_size"] = args.batch_size
    if args.freeze_encoder:
        cfg["finetune"]["freeze_encoder"] = True
    if args.lr is not None:
        if args.stage == "finetune":
            cfg["finetune"]["lr"] = args.lr
        else:
            cfg["pretrain"]["lr"] = args.lr
    if args.head_lr is not None:
        cfg["finetune"]["head_lr"] = args.head_lr

    set_seed(int(cfg.get("seed", 42)))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.set_float32_matmul_precision("high")
    print(
        f"Using device: {device}"
        + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else "")
    )

    pretrained_path = Path(args.pretrained_ckpt) if args.pretrained_ckpt else None

    if args.stage in {"pretrain", "both"}:
        pretrained_path = run_pretrain(cfg, device, resume_arg=args.resume)

    if args.stage in {"finetune", "both"}:
        if pretrained_path is None:
            local_dir = Path(cfg["output"]["local_dir"])
            drive_dir = (
                Path(cfg["output"]["drive_ckpt_dir"])
                if cfg["output"].get("drive_ckpt_dir")
                else None
            )
            pretrained_path = resolve_resume_path(
                "auto", local_dir, drive_dir, "pretrain_latest.pt"
            )
        run_finetune(
            cfg,
            device,
            pretrained_ckpt=pretrained_path,
            resume_arg=args.resume if args.stage == "finetune" else None,
        )


if __name__ == "__main__":
    main()
