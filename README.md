# ordcon-pytorch

Unofficial, paper-faithful PyTorch implementation of **OrdCon**: _"From Age
Estimation to Age-Invariant Face Recognition: Generalized Age Feature Extraction
Using Order-Enhanced Contrastive Learning"_ (Wang et al., CC BY 4.0).

> **Disclaimer:** This is an independent, unofficial open-source implementation
> created for research reproducibility and clean pretrained weights. No raw
> dataset images are hosted in this repository.

---

## Project Status

- [x] **Phase 0 — Cloud Data Pipeline:** `dlib` 68-landmark eye-position
      alignment (`128×128`), identity-disjoint 80/10/10 splits, 6-year age
      groups, and `.tar` packing for Google Colab (`data/prepare_datasets.py`,
      `notebooks/prepare_datasets.ipynb`).
- [x] **Phase 1 — OrdCon-AE Core & Unit Tests:** Scratch `ResNet-50` + 2048-D
      head, memory-efficient `O(N² + MN)` `OrderLearningLoss`,
      `SoftProxyMatchingLoss` ($\lambda = 0.8$), `LARS` + exact single-GPU
      `GradCache`, `MAE` + `Div` metrics, and 6/6 verified mathematical unit
      tests (`tests/test_ordcon_ae.py`).
- [x] **Phase 2 — Age Estimation Training, Visualization & Stage-2 Ablations:**
      Full 400-epoch UTKFace pretraining from scratch, Stage-2 SGD L1
      fine-tuning, cross-dataset evaluation (`UTKFace → FG-NET`), UMAP manifold
      visualizations (Paper Figs. 1, 4, 5), and checkpoint selection ablation.
- [ ] **Phase 3 & 4 — Age-Invariant Face Recognition (AIFR):** Multitask Age +
      ID heads, multi-positive contrastive ID loss ($\mathcal{L}_{id}$), offline
      6-year aging synthesis (SAM/CUSP), GRL ramp-up after epoch 500, and Rank-1
      / `Align` benchmarks.

---

## Paper-Faithful Architecture & Engineering Notes

- **Backbone (Strictly From Scratch):**
  `torchvision.models.resnet50(weights=None)` (no ImageNet, IMDB-WIKI, or
  ArcFace pretraining) with a `2048-D` FC age head and an added
  `Linear(2048, 1)` regression layer for Stage-2 L1 fine-tuning.
- **Preprocessing:** `dlib` 68-point facial landmark detection, eye-position
  alignment, cropped & resized to `128×128`, with two-view augmentations
  (`RandomResizedCrop`, `RandomHorizontalFlip`, `ColorJitter`).
- **Objectives:** $\mathcal{L}_{contrast} = \mathcal{L}_{order} + \lambda
  \mathcal{L}_{proxy}$ with $\lambda = 0.8$ and $\tau = 0.1$, trained with
  `LARS` + linear warmup cosine decay and exact single-GPU `GradCache`.
- **Verified Mathematical & Numerical Stabilizations:**
  1. **`O(N² + MN)` Order Loss (`losses/order_loss.py`):** Exact dot-product
     reformulation avoiding `[N, N, 2048]` tensors (~137 GB at $N=4096$ reduced
     to ~200 MB), verified against a brute-force reference in both forward and
     backward passes.
  2. **Eq. (8) Regressive Reference Index Fix:** Uses $v_b^{(i,j)} = v(c_{y_i},
     c_{y_j})$ matching the $(i, j)$ direction of $v_d^{(i,j)} = norm(z_i -
     z_j)$, with directional denominator masking ($y_i < y_k$ / $y_i > y_k$) and
     NaN-free boundary handling at $y_{\min}$ and $y_{\max}$.
  3. **Soft Proxy Log-Form (`losses/soft_proxy_loss.py`):** Wraps
     $\mathcal{L}_{spm}$ inside numerically stable `log` / `logsumexp` with
     age-difference weights $w(y_i, z) = \sigma(|y_i - z| / \max_{z'} |y_i -
     z'|)$.
  4. **Unit-Sphere Stage-2 Alignment (`models/ordcon_net.py`):** L2-normalizes
     $z_{age}$ before `Linear(2048, 1)`, initializes the regression bias to the
     mean training age, and uses separate `head_lr` + gradient clipping for
     spike-free SGD L1 fine-tuning.

---

## Phase 2 Results — Age Estimation (Scratch ResNet-50 on UTKFace)

Trained strictly from scratch on **UTKFace (uncropped In-the-Wild, 24,106
aligned faces, 80/10/10 split: 19,284 train / 2,411 val / 2,411 test, ages
1–116)** for 400 contrastive epochs (`batch_size=512`, `1,024` two-crop views,
`LARS`, `BF16` on NVIDIA L4), and evaluated both homogeneously on UTKFace test
and cross-dataset on **all 1,002 unseen FG-NET faces** (ages 0–69).

### Stage-2 Fine-Tuning & Checkpoint Selection Ablation

| Variant                                        | Stage-1 Checkpoint                    | UTK Val MAE ↓ | UTK Test MAE ↓ | UTK Div ↑  | FG-NET Cross MAE ↓ | FG-NET Cross Div ↑ |
| :--------------------------------------------- | :------------------------------------ | :-----------: | :------------: | :--------: | :----------------: | :----------------: |
| Ep400 Baseline (`lr=0.01`, 100 ep)             | Epoch 400 (`pretrain_latest.pt`)      |     5.218     |     5.370      |   0.2990   |       6.529        |       0.2802       |
| Ep400 Linear Probe (`frozen`, 30 ep)           | Epoch 400 (`pretrain_latest.pt`)      |     8.541     |     8.622      |   0.1180   |       11.850       |       0.1317       |
| Ep400 Gentle Finetune (`lr=0.001`, 40 ep)      | Epoch 400 (`pretrain_latest.pt`)      |     5.181     |     5.336      |   0.3439   |       6.484        |       0.2480       |
| **Ep60 Best-Div Finetune (`lr=0.001`, 40 ep)** | **Epoch 60 (`pretrain_best_div.pt`)** |   **4.935**   |   **5.164**    | **0.5489** |     **6.098**      |     **0.4968**     |

**Key Findings:**

- Selecting the Stage-1 checkpoint by peak validation **Divergence of Direction
  Vectors (`Div`)** (`pretrain_best_div.pt`, Epoch 60) combined with gentle
  end-to-end Stage-2 fine-tuning (`lr=0.001`, `head_lr=0.5`) achieves the best
  result across **every metric**: **`5.164` MAE (`Div = 0.5489`)** on UTKFace
  test and **`6.098` MAE (`Div = 0.4968`)** cross-dataset on unseen FG-NET.
- End-to-end unfrozen fine-tuning outperforms frozen linear probing by >3.4
  years MAE on UTKFace and >5.3 years MAE on FG-NET because it gently unbends
  curvature in the contrastive manifold.

### Learned Age Feature Space Visualizations

#### Feature Space Evolution Across Pretraining Epochs (Reproducing Paper Fig. 4)

![OrdCon UTKFace Epoch Evolution](assets/fig4_utkface_epoch_evolution.png)

At **Epoch 60 (`Div = 0.4507`)**, OrdCon forms a single, continuous, unbroken
aging ribbon from infants (dark green) to elderly faces (pale yellow-green).
Continuing contrastive training to Epochs 200–400 on a 19k dataset progressively
over-separates the youngest tail into a detached segment (`Div = 0.1180`),
visually explaining why `Ep60 Best-Div Finetune` generalizes best.

#### Stage-1 Contrastive & Stage-2 Fine-Tuning Curves (UTKFace)

![OrdCon UTKFace Training Curves](assets/ae_utkface_training_curves.png)

#### Cross-Dataset Generalization Manifold & Trajectory Hypothesis Verification (`UTKFace → Unseen FG-NET`, Paper Fig. 5 Style)

To verify that peak-`Div` checkpoint selection (Epoch 60) genuinely improves individual aging-trajectory order on unseen faces—not just aggregate MAE—we measured per-subject monotonicity across all 82 unseen FG-NET subjects (projection onto the global youngest→eldest axis $v_{\text{overall}}$):

| Checkpoint | FG-NET Cross `Div` ↑ | Mean Subject Spearman $\rho$ ↑ | Within-Subject Forward Pairs ↑ | `fgnet_048` (0→54y) $\rho$ | `fgnet_062` (3→54y) $\rho$ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Epoch 400 Pretrain (`pretrain_latest.pt`) | 0.1316 | 0.4932 | 68.55% | 0.7000 | 0.8392 |
| Epoch 60 Best-Div Pretrain (`pretrain_best_div.pt`) | 0.3315 | 0.7284 | 80.20% | 0.7706 | 0.8671 |
| **Epoch 60 Best-Div Finetuned (`finetune_best_mae.pt`)** | **0.4965** | **0.8206** | **85.42%** | **0.8176** | **0.8951** |

- **Epoch 60 Best-Div Pretrain** immediately eliminates the folded infant tail seen at Epoch 400, forming a smooth unbroken arch across unseen FG-NET (`Div`: `0.1316 → 0.3315`, Mean $\rho$: `0.493 → 0.728`, Forward pairs: `68.6% → 80.2%`).
- **Epoch 60 Best-Div Gentle Finetuning** straightens the manifold even further (`Div = 0.4965`, **Mean Spearman $\rho = 0.821$**, **85.4% chronologically ordered within-subject pairs**, with `fgnet_062` reaching $\rho = 0.90$).

**Stage-1 Epoch 60 Best-Div Pretrain (`Div = 0.3315`, Mean $\rho = 0.728$):**

![OrdCon FG-NET Cross-Dataset UMAP Ep60 Pretrain](assets/fig5_fgnet_cross_umap_ep60_pretrain.png)

**Stage-2 Epoch 60 Best-Div Gentle Finetuned (`Div = 0.4965`, Mean $\rho = 0.821$):**

![OrdCon FG-NET Cross-Dataset UMAP Ep60 Finetuned](assets/fig5_fgnet_cross_umap_ep60_finetuned.png)

---

## Repository Structure

```text
ordcon-pytorch/
├── assets/                   # Verified training curves & UMAP figures
├── configs/                  # YAML experiment configs (ae_sanity, ae_utkface, ae_agedb)
├── data/
│   ├── prepare_datasets.py   # dlib 68-landmark eye alignment (128x128), splits & .tar packing
│   ├── dataset.py            # OrdConDataset loader with contiguous proxy age vocabulary
│   └── transforms.py         # TwoCropTransform & Section IV.B.1 augmentations
├── losses/
│   ├── order_loss.py         # O(N^2 + MN) OrderLearningLoss (L_progressive + L_regressive)
│   ├── soft_proxy_loss.py    # SoftProxyMatchingLoss (with log-form & age-diff weights)
│   └── ordcon_loss.py        # Combined L_order + 0.8 * L_proxy
├── metrics/
│   └── eval_ae.py            # MAE & Divergence of Direction Vectors (Eqs. 24-25)
├── models/
│   ├── ordcon_net.py         # Scratch ResNet-50 encoder, 2048-D head & Stage-2 estimator
│   ├── proxies.py            # Learnable AgeProxies (static assignment)
│   └── grl.py                # Gradient Reversal Layer & Eq. 26 ramp-up schedule (AIFR)
├── notebooks/
│   ├── prepare_datasets.ipynb        # Colab Free CPU data prep -> Google Drive .tar
│   ├── colab_runner.ipynb            # 5-cell Colab GPU training launcher
│   └── ae_eval_and_ablation.ipynb    # UMAP plots & Stage-2 fine-tuning ablations
├── tests/
│   └── test_ordcon_ae.py     # Math, boundary, GradCache, GRL & end-to-end unit tests
├── utils/
│   ├── lars.py               # LARS optimizer & WarmupCosineLR
│   ├── grad_cache.py         # Exact single-GPU GradCache with BN/RNG preservation
│   ├── checkpoint.py         # Atomic local + Google Drive checkpoint syncing
│   └── visualize.py          # 2D UMAP manifold & epoch evolution plotting
├── requirements.txt
├── train_ae.py               # Two-stage Age Estimation training & evaluation
└── train_aifr.py             # (Phase 3/4) Multitask AIFR training
```

---

## Quickstart

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Prepare Datasets (Colab Free CPU — 0 Compute Units)

Run [`notebooks/prepare_datasets.ipynb`](notebooks/prepare_datasets.ipynb) on a
free Colab CPU runtime, or via CLI:

```bash
python data/prepare_datasets.py \
    --dataset utkface \
    --raw_dir /content/raw/utkface \
    --out_dir /content/drive/MyDrive/ordcon_data \
    --img_size 128
```

### 3. Verify Unit Tests

```bash
python tests/test_ordcon_ae.py
```

### 4. Train & Evaluate OrdCon-AE

Use [`notebooks/colab_runner.ipynb`](notebooks/colab_runner.ipynb) in Google
Colab, or run via CLI:

```bash
# Full Stage 1 (400 ep LARS) + Stage 2 (SGD L1) + Cross-Dataset eval on FG-NET
python train_ae.py --config configs/ae_utkface.yaml --stage both --resume auto

# Stage-2 gentle fine-tuning from best-Div checkpoint
python train_ae.py \
    --config configs/ae_utkface.yaml \
    --stage finetune \
    --pretrained_ckpt /path/to/pretrain_best_div.pt \
    --lr 0.001 --head_lr 0.5 --epochs 40
```

### 5. Visualize Learned Age Space (UMAP)

```bash
python -m utils.visualize \
    --ckpt /path/to/pretrain_best_div.pt \
    --data_dir /content/data/fgnet \
    --split all \
    --highlight_subjects 2 \
    --out_path assets/fgnet_umap.png
```

---

## Citation & License

This codebase is released under the [MIT License](LICENSE). If you use OrdCon in
your research, please cite the original authors' paper (released under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)):

```bibtex
@article{wang2025ordcon,
  title   = {From Age Estimation to Age-Invariant Face Recognition: Generalized Age Feature Extraction Using Order-Enhanced Contrastive Learning},
  author  = {Wang, Haoyi and Sanchez, Victor and Li, Chang-Tsun and Clarke, Nathan},
  journal = {IEEE Transactions (Author's Accepted Manuscript, University of Warwick WRAP)},
  url     = {http://wrap.warwick.ac.uk/194496}
}
```
