"""
Feature-Space Visualization for OrdCon (Reproducing Paper Figs. 1, 4, and 5):
  - 2D UMAP (or t-SNE fallback) of L2-normalized 2048-D age features colored by age
  - Individual subject aging trajectory overlay on FG-NET (Paper Fig. 1 bottom / Fig. 5)
  - Multi-epoch progression strip across saved pretrain checkpoints (Paper Fig. 4)

CLI Usage:
    python -m utils.visualize \
        --ckpt /content/drive/MyDrive/ordcon_checkpoints/ae_utkface_resnet50/pretrain_latest.pt \
        --data_dir /content/data/fgnet \
        --split all \
        --out_path /content/drive/MyDrive/ordcon_checkpoints/ae_utkface_resnet50/plots/fgnet_umap.png \
        --highlight_subjects 2
"""

import argparse
from pathlib import Path
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import spearmanr
from torch.utils.data import DataLoader

from data import OrdConDataset, get_eval_transforms
from metrics import compute_divergence, extract_ae_features
from models import OrdConEncoder
from utils.checkpoint import load_checkpoint


def load_encoder_from_ckpt(
    ckpt_path: str | Path,
    device: torch.device,
    feat_dim: int = 2048,
) -> OrdConEncoder:
    """Load OrdConEncoder weights from either a Stage-1 or Stage-2 checkpoint."""
    ckpt = load_checkpoint(ckpt_path, map_location="cpu")
    encoder = OrdConEncoder(feat_dim=feat_dim, multitask=False)

    if "encoder" in ckpt:
        encoder.load_state_dict(ckpt["encoder"])
    elif "model" in ckpt:
        enc_state = {
            k.removeprefix("encoder."): v
            for k, v in ckpt["model"].items()
            if k.startswith("encoder.")
        }
        encoder.load_state_dict(enc_state)
    else:
        raise KeyError(
            f"Checkpoint {ckpt_path} contains neither 'encoder' nor 'model' weights."
        )

    return encoder.to(device).eval()


def reduce_2d(
    features: np.ndarray,
    method: str = "umap",
    seed: int = 42,
    n_neighbors: int = 25,
    min_dist: float = 0.25,
) -> tuple[np.ndarray, str]:
    """Project [N, D] normalized features into 2D using UMAP (with t-SNE fallback)."""
    if method == "umap":
        try:
            import umap

            reducer = umap.UMAP(
                n_components=2,
                n_neighbors=min(n_neighbors, max(5, len(features) - 1)),
                min_dist=min_dist,
                metric="cosine",
                random_state=seed,
            )
            return reducer.fit_transform(features), "UMAP"
        except ImportError:
            print("Warning: umap-learn not installed; falling back to t-SNE.")

    from sklearn.manifold import TSNE

    perplexity = min(30, max(5, (len(features) - 1) // 3))
    reducer = TSNE(
        n_components=2,
        perplexity=perplexity,
        metric="cosine",
        init="pca",
        random_state=seed,
    )
    return reducer.fit_transform(features), "t-SNE"


def _extract_for_plot(
    ckpt_path: str | Path,
    data_dir: str | Path,
    split: str,
    device: torch.device,
    img_size: int = 128,
    max_samples: Optional[int] = 3000,
    seed: int = 42,
):
    ds = OrdConDataset(
        root_dir=data_dir,
        split=split,
        transform=get_eval_transforms(img_size=img_size),
        subset_size=max_samples,
        seed=seed,
    )
    loader = DataLoader(
        ds,
        batch_size=min(256, len(ds)),
        shuffle=False,
        num_workers=2,
        pin_memory=device.type == "cuda",
    )
    encoder = load_encoder_from_ckpt(ckpt_path, device=device)
    feats, ages = extract_ae_features(encoder, loader, device=device)
    div_score = compute_divergence(feats, ages)
    feats_norm = F.normalize(feats.float(), dim=-1).numpy()
    return feats_norm, ages.numpy(), ds.identities, div_score


def _select_highlight_subjects(
    ages: np.ndarray,
    identities: list[str],
    highlight_subjects: int,
    min_samples: int = 6,
) -> list[tuple[float, int, str, list[int]]]:
    """Pick subjects with >= min_samples photos and widest age span (deterministic)."""
    subj_to_idx: dict[str, list[int]] = {}
    for i, sid in enumerate(identities):
        subj_to_idx.setdefault(sid, []).append(i)

    candidates = []
    for sid, idxs in subj_to_idx.items():
        if len(idxs) >= min_samples:
            span = float(ages[idxs].max() - ages[idxs].min())
            candidates.append((span, len(idxs), sid, idxs))
    candidates.sort(reverse=True)
    return candidates[:highlight_subjects]


def compute_trajectory_monotonicity(
    feats_norm: np.ndarray,
    ages: np.ndarray,
    identities: list[str],
    min_samples: int = 6,
    eps: float = 1e-8,
) -> dict:
    """
    Quantify how monotonically individual subjects move along the global
    youngest->eldest aging axis v_overall:
      - mean_spearman: average Spearman rank correlation between chronological
        age and projection onto v_overall across all subjects with >= min_samples.
      - pairwise_forward_acc: fraction of chronological within-subject pairs
        (age_a < age_b) that advance positively along v_overall.
      - per_subject: {sid: spearman_rho} for inspection.
    """
    min_age, max_age = float(ages.min()), float(ages.max())
    c_young = feats_norm[ages == min_age].mean(axis=0)
    c_old = feats_norm[ages == max_age].mean(axis=0)
    v_overall = c_old - c_young
    v_norm = float(np.linalg.norm(v_overall))
    if v_norm < eps:
        return {
            "mean_spearman": 0.0,
            "pairwise_forward_acc": 0.0,
            "num_subjects": 0,
            "per_subject": {},
        }
    v_overall = v_overall / v_norm
    proj = feats_norm @ v_overall  # [N]

    subj_to_idx: dict[str, list[int]] = {}
    for i, sid in enumerate(identities):
        subj_to_idx.setdefault(sid, []).append(i)

    per_subject: dict[str, float] = {}
    fwd_correct = 0
    fwd_total = 0

    for sid, idxs in subj_to_idx.items():
        if len(idxs) < min_samples:
            continue
        s_ages = ages[idxs]
        s_proj = proj[idxs]
        if np.unique(s_ages).size < 2:
            continue
        rho, _ = spearmanr(s_ages, s_proj)
        if np.isfinite(rho):
            per_subject[sid] = float(rho)

        # Within-subject ordered pair accuracy along v_overall
        for a in range(len(idxs)):
            for b in range(len(idxs)):
                if s_ages[a] < s_ages[b]:
                    fwd_total += 1
                    if s_proj[b] > s_proj[a]:
                        fwd_correct += 1

    mean_rho = float(np.mean(list(per_subject.values()))) if per_subject else 0.0
    fwd_acc = (fwd_correct / fwd_total) if fwd_total > 0 else 0.0
    return {
        "mean_spearman": mean_rho,
        "pairwise_forward_acc": fwd_acc,
        "num_subjects": len(per_subject),
        "per_subject": per_subject,
    }


def _draw_trajectories(
    ax,
    coords: np.ndarray,
    ages: np.ndarray,
    candidates: list[tuple[float, int, str, list[int]]],
    per_subject_rho: Optional[dict[str, float]] = None,
) -> None:
    """Plot background manifold and individual subject aging trajectories on `ax`."""
    ax.scatter(
        coords[:, 0], coords[:, 1], c="#d8d8d8", s=12, alpha=0.5, edgecolors="none"
    )
    palette = ["#d62728", "#1f77b4", "#ff7f0e", "#9467bd"]
    for k, (_, _, sid, idxs) in enumerate(candidates):
        order = sorted(idxs, key=lambda idx: ages[idx])
        pts = coords[order]
        color = palette[k % len(palette)]
        rho_str = (
            f", ρ={per_subject_rho[sid]:.2f}"
            if per_subject_rho and sid in per_subject_rho
            else ""
        )
        ax.plot(
            pts[:, 0],
            pts[:, 1],
            "-o",
            color=color,
            linewidth=1.8,
            markersize=5.5,
            label=f"{sid} ({int(ages[order[0]])}→{int(ages[order[-1]])} yrs{rho_str})",
        )
        # Annotate start (youngest) and end (oldest) ages
        ax.annotate(
            f"{int(ages[order[0]])}",
            (pts[0, 0], pts[0, 1]),
            fontsize=8,
            fontweight="bold",
            color=color,
            xytext=(4, 4),
            textcoords="offset points",
        )
        ax.annotate(
            f"{int(ages[order[-1]])}",
            (pts[-1, 0], pts[-1, 1]),
            fontsize=8,
            fontweight="bold",
            color=color,
            xytext=(4, 4),
            textcoords="offset points",
        )

    ax.legend(loc="best", fontsize=8.5)
    ax.set_xticks([])
    ax.set_yticks([])


def plot_age_manifold(
    ckpt_path: str | Path,
    data_dir: str | Path,
    split: str = "test",
    out_path: Optional[str | Path] = None,
    title: Optional[str] = None,
    method: str = "umap",
    max_samples: Optional[int] = 3000,
    highlight_subjects: int = 0,
    seed: int = 42,
    show: bool = False,
) -> dict:
    """
    Reproduce Paper Fig. 1 / Fig. 5:
      - Scatter plot of 2D projected age features colored by chronological age.
      - When highlight_subjects > 0 (e.g. on FG-NET/AgeDB with repeated IDs),
        draws trajectories for subjects with the widest age span.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    feats_norm, ages, identities, div_score = _extract_for_plot(
        ckpt_path, data_dir, split, device, max_samples=max_samples, seed=seed
    )
    coords, used_method = reduce_2d(feats_norm, method=method, seed=seed)
    mono = (
        compute_trajectory_monotonicity(feats_norm, ages, identities)
        if highlight_subjects > 0
        else None
    )

    has_trajectories = highlight_subjects > 0
    nrows = 2 if has_trajectories else 1
    fig, axes = plt.subplots(
        nrows, 1, figsize=(8.5, 5.2 * nrows), squeeze=False
    )

    # Top panel: full age manifold (green gradient matching Paper Fig. 1 / Fig. 4)
    ax0 = axes[0, 0]
    sc = ax0.scatter(
        coords[:, 0],
        coords[:, 1],
        c=ages,
        cmap="YlGn_r",
        s=14,
        alpha=0.85,
        edgecolors="none",
    )
    cbar = fig.colorbar(sc, ax=ax0, fraction=0.04, pad=0.02)
    cbar.set_label("Age (years)")
    base_title = title or f"{Path(data_dir).name} ({split}) — {used_method}"
    mono_str = (
        f" | Mean ρ={mono['mean_spearman']:.3f}"
        if mono and mono["num_subjects"] > 0
        else ""
    )
    ax0.set_title(
        f"{base_title} | N={len(ages)} | Div={div_score:.4f}{mono_str}", fontsize=11
    )
    ax0.set_xticks([])
    ax0.set_yticks([])

    # Optional bottom panel: subject aging trajectories (Paper Fig. 1 bottom / Fig. 5)
    if has_trajectories:
        ax1 = axes[1, 0]
        candidates = _select_highlight_subjects(ages, identities, highlight_subjects)
        _draw_trajectories(
            ax1,
            coords,
            ages,
            candidates,
            per_subject_rho=mono["per_subject"] if mono else None,
        )
        ax1.set_title("Individual Aging Trajectories (Youngest → Oldest)", fontsize=11)

    plt.tight_layout()
    if out_path is not None:
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=200, bbox_inches="tight")
        print(f"Saved manifold plot to {out_path}")
    if show:
        plt.show()
    else:
        plt.close(fig)

    res = {"div": div_score, "num_samples": len(ages), "method": used_method}
    if mono is not None:
        res["mean_spearman"] = mono["mean_spearman"]
        res["pairwise_forward_acc"] = mono["pairwise_forward_acc"]
    return res


def plot_trajectory_comparison(
    ckpt_paths: list[tuple[str, str | Path]],
    data_dir: str | Path,
    split: str = "all",
    out_path: Optional[str | Path] = None,
    method: str = "umap",
    max_samples: Optional[int] = 3000,
    highlight_subjects: int = 2,
    seed: int = 42,
    show: bool = False,
) -> list[dict]:
    """
    Side-by-side hypothesis test across checkpoints (e.g. Ep400 vs Ep60 Best-Div
    Pretrain vs Ep60 Best-Div Finetuned) on cross-dataset FG-NET:
      - Row 1: Full UMAP age manifold colored by age + Div & Mean Spearman rho.
      - Row 2: Individual aging trajectories of the exact same subjects.
    """
    valid_ckpts = [(lbl, Path(p)) for lbl, p in ckpt_paths if Path(p).exists()]
    if not valid_ckpts:
        raise FileNotFoundError("None of the specified checkpoints exist.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    n_cols = len(valid_ckpts)
    fig, axes = plt.subplots(2, n_cols, figsize=(5.4 * n_cols, 9.2), squeeze=False)

    summary = []
    sc = None
    for col, (label, path) in enumerate(valid_ckpts):
        feats_norm, ages, identities, div_score = _extract_for_plot(
            path, data_dir, split, device, max_samples=max_samples, seed=seed
        )
        coords, used_method = reduce_2d(feats_norm, method=method, seed=seed)
        mono = compute_trajectory_monotonicity(feats_norm, ages, identities)
        candidates = _select_highlight_subjects(ages, identities, highlight_subjects)

        ax_top = axes[0, col]
        sc = ax_top.scatter(
            coords[:, 0],
            coords[:, 1],
            c=ages,
            cmap="YlGn_r",
            s=12,
            alpha=0.85,
            edgecolors="none",
        )
        ax_top.set_title(
            f"{label}\nDiv={div_score:.4f} | Mean ρ={mono['mean_spearman']:.3f} "
            f"| Fwd={mono['pairwise_forward_acc'] * 100:.1f}%",
            fontsize=10.5,
        )
        ax_top.set_xticks([])
        ax_top.set_yticks([])

        ax_bot = axes[1, col]
        _draw_trajectories(
            ax_bot,
            coords,
            ages,
            candidates,
            per_subject_rho=mono["per_subject"],
        )
        ax_bot.set_title("Individual Aging Trajectories (Youngest → Oldest)", fontsize=10)

        subj_metrics = {
            sid: round(mono["per_subject"].get(sid, float("nan")), 4)
            for _, _, sid, _ in candidates
        }
        summary.append(
            {
                "label": label,
                "ckpt": str(path),
                "div": round(div_score, 4),
                "mean_spearman": round(mono["mean_spearman"], 4),
                "pairwise_forward_acc": round(mono["pairwise_forward_acc"] * 100.0, 2),
                **subj_metrics,
            }
        )

    if sc is not None:
        cbar = fig.colorbar(
            sc, ax=axes[0, :].ravel().tolist(), fraction=0.018, pad=0.015
        )
        cbar.set_label("Age (years)")

    fig.suptitle(
        f"Cross-Dataset Manifold & Trajectory Hypothesis Test ({Path(data_dir).name})",
        fontsize=13,
        y=1.01,
    )
    plt.tight_layout()
    if out_path is not None:
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=200, bbox_inches="tight")
        print(f"Saved comparison plot to {out_path}")
    if show:
        plt.show()
    else:
        plt.close(fig)

    return summary


def plot_epoch_evolution(
    ckpt_paths: list[tuple[str, str | Path]],
    data_dir: str | Path,
    split: str = "test",
    out_path: Optional[str | Path] = None,
    method: str = "umap",
    max_samples: Optional[int] = 2500,
    seed: int = 42,
    show: bool = False,
) -> list[dict]:
    """
    Reproduce Paper Fig. 4: side-by-side feature-space evolution across
    multiple pretraining epochs (e.g. Epoch 60, 100, 200, 400).
    """
    valid_ckpts = [(lbl, Path(p)) for lbl, p in ckpt_paths if Path(p).exists()]
    if not valid_ckpts:
        raise FileNotFoundError("None of the specified checkpoints exist.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    n_panels = len(valid_ckpts)
    fig, axes = plt.subplots(1, n_panels, figsize=(4.5 * n_panels, 4.2), squeeze=False)

    summary = []
    sc = None
    for idx, (label, path) in enumerate(valid_ckpts):
        feats_norm, ages, _, div_score = _extract_for_plot(
            path, data_dir, split, device, max_samples=max_samples, seed=seed
        )
        coords, used_method = reduce_2d(feats_norm, method=method, seed=seed)
        ax = axes[0, idx]
        sc = ax.scatter(
            coords[:, 0],
            coords[:, 1],
            c=ages,
            cmap="YlGn_r",
            s=10,
            alpha=0.8,
            edgecolors="none",
        )
        ax.set_title(f"{label}\nDiv={div_score:.4f}", fontsize=11)
        ax.set_xticks([])
        ax.set_yticks([])
        summary.append({"label": label, "ckpt": str(path), "div": div_score})

    if sc is not None:
        cbar = fig.colorbar(sc, ax=axes.ravel().tolist(), fraction=0.02, pad=0.02)
        cbar.set_label("Age (years)")

    fig.suptitle(
        f"OrdCon Learned Age Feature Space Evolution ({Path(data_dir).name} {split})",
        fontsize=12,
        y=1.02,
    )
    if out_path is not None:
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=200, bbox_inches="tight")
        print(f"Saved evolution plot to {out_path}")
    if show:
        plt.show()
    else:
        plt.close(fig)

    return summary


def main():
    parser = argparse.ArgumentParser(description="Visualize OrdCon learned age space.")
    parser.add_argument("--ckpt", required=True, type=str, help="Checkpoint path.")
    parser.add_argument("--data_dir", required=True, type=str, help="Unpacked dataset dir.")
    parser.add_argument("--split", default="test", choices=["train", "val", "test", "all"])
    parser.add_argument("--out_path", required=True, type=str, help="Output PNG path.")
    parser.add_argument("--method", default="umap", choices=["umap", "tsne"])
    parser.add_argument("--max_samples", type=int, default=3000)
    parser.add_argument("--highlight_subjects", type=int, default=0)
    parser.add_argument("--title", type=str, default=None)
    args = parser.parse_args()

    plot_age_manifold(
        ckpt_path=args.ckpt,
        data_dir=args.data_dir,
        split=args.split,
        out_path=args.out_path,
        title=args.title,
        method=args.method,
        max_samples=args.max_samples,
        highlight_subjects=args.highlight_subjects,
        show=False,
    )


if __name__ == "__main__":
    main()
