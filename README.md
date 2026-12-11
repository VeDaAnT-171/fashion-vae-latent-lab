# 2D Latent Fashion VAE Lab: Probabilistic Generation, Rate-Distortion & Manifold Diagnostics

[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-CPU%20Trainer-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Pure%20NumPy%20App-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Ruff](https://img.shields.io/badge/lint-ruff-261230?logo=ruff&logoColor=white)](https://docs.astral.sh/ruff/)
[![CI](https://img.shields.io/badge/CI-pytest%20%2B%20ruff-22C55E)](#testing--code-quality)

A production-grade generative modelling package and interactive latent-space explorer for **Fashion-MNIST (60,000 train / 10,000 test)** that compresses $28 \times 28 = 784$ grayscale garment pixels into just **two latent numbers $(z_1, z_2)$** via an exact **807,700-parameter** symmetric MLP Variational Autoencoder, contrasts $\beta$-VAE Rate-Distortion regimes ($\beta \in \{0.0, 1.0, 4.0\}$) against a 16D bottleneck, and deploys **pure-NumPy live decoding** (`< 1 ms` per synthesis query, zero PyTorch runtime wheels).

---

## Architecture & Decoupled Deployment Design

```text
Offline CPU Training (PyTorch)                  Committed Artifacts (< 4.2 MB)            Live Streamlit Runtime (NumPy Only)
──────────────────────────────                  ──────────────────────────────            ───────────────────────────────────
Fashion-MNIST (60k / 10k)                       artifacts/                                app/dashboard.py
  │                                               ├── decoders_fp16.npz   (2.17 MB)         ├── Tab 1: 144-Garment Manifold
  ▼                                               ├── sample_recons.npz   (1.58 MB)         │          & 2D Latent Space Atlas
FashionVAE (784 → 512 → [μ:2, logσ²:2])           ├── latent_proj.parquet (0.42 MB)         ├── Tab 2: Live (z₁, z₂) Dream Lab,
  │  Reparameterisation: z = μ + σ ⊙ ε            ├── benchmark_sum.json  (22 KB)           │          SLERP/LERP & Vector Arith
  ▼                                               ├── class_centroids.json(13 KB)           ├── Tab 3: Rate-Distortion Frontier
Decoder (2 → 512 → 784 → Sigmoid)                 └── train_hist.parquet  (12 KB)           └── Tab 4: Uncertainty & OOD AUROC
  │                                                       │                                         ▲
  └──► scripts/run_pipeline.py ───────────────────────────┴─────────────────────────────────────────┘
       (Trains ae_beta0, vae_beta1, vae_beta4, vae_d16)             Pure-NumPy NumpyDecoder (< 1 ms, 0 PyTorch imports)
```

### Exact 807,700-Parameter Canonical Count (`latent_dim=2, hidden_dim=512`)

| Layer | Tensor Shapes | Parameter Formula | Parameters |
| :--- | :--- | :--- | ---: |
| `encoder_fc1` | `784 → 512` | $784 \times 512 + 512$ | 401,920 |
| `encoder_out` | `512 → 4` ($\mu, \log\sigma^2$) | $512 \times 4 + 4$ | 2,052 |
| `decoder_fc1` | `2 → 512` | $2 \times 512 + 512$ | 1,536 |
| `decoder_out` | `512 → 784` | $512 \times 784 + 784$ | 402,192 |
| **Total** | | | **807,700** |

---

## Core VAE Mathematics

### 1. Negative $\beta$-ELBO & Rate-Distortion Objective

Maximising the marginal log-likelihood $\log p_\theta(x)$ is intractable, so we minimise the negative $\beta$-Evidence Lower Bound—trading pixel reconstruction fidelity (**Distortion**) against posterior regularisation (**Rate**) toward an isotropic standard normal prior $p(z) = \mathcal{N}(0, I)$:

$$
\mathcal{L}_\beta(\theta, \phi; x) = \underbrace{-\sum_{p=1}^{784} \left[ x_p \log \hat{x}_p + (1 - x_p) \log(1 - \hat{x}_p) \right]}_{\text{Distortion: BCE}(x, \hat{x})} + \beta \cdot \underbrace{D_{\text{KL}}\!\left(q_\phi(z \mid x) \,\Vert{}\, \mathcal{N}(0, I)\right)}_{\text{Rate (Information Bottleneck)}}
$$

### 2. Closed-Form Diagonal Gaussian KL Divergence

For a diagonal Gaussian variational posterior $q_\phi(z \mid x) = \mathcal{N}(\mu(x), \operatorname{diag}(\sigma^2(x)))$, the KL divergence to $\mathcal{N}(0, I)$ evaluates analytically with zero Monte Carlo variance:

$$
D_{\text{KL}}\!\left(q_\phi(z \mid x) \,\Vert{}\, \mathcal{N}(0, I)\right) = -\frac{1}{2} \sum_{j=1}^{d} \left(1 + \log \sigma_j^2 - \mu_j^2 - \sigma_j^2\right)
$$

### 3. Reparameterisation Trick

Sampling $z \sim \mathcal{N}(\mu, \sigma^2)$ directly blocks gradient flow; expressing $z$ as a deterministic transform of external auxiliary noise $\epsilon \sim \mathcal{N}(0, I)$ enables end-to-end backpropagation through both $\mu$ and $\log\sigma^2$:

$$
z = \mu + \exp\!\left(\tfrac{1}{2}\log\sigma^2\right) \odot \epsilon, \qquad \epsilon \sim \mathcal{N}(0, I)
$$

---

## Measured Benchmark Results (15 Epochs on CPU, Seed = 42)

All metrics below are measured directly on the 10,000-image Fashion-MNIST test split and 2,000 synthetic Out-of-Distribution (OOD) probes (`uniform_noise`, `inverted_garment`, `rotated_90`, `checkerboard`), stored in [`artifacts/benchmark_summary.json`](artifacts/benchmark_summary.json):

| Model | Latent Dim | $\beta$ | Params | Test BCE (nats) | Test KL (nats) | PSNR (dB) | SSIM | Active Units | 5-NN Purity | Prior $W_2$ | OOD AUROC |
| :--- | :---: | :---: | ---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`ae_beta0`** (Deterministic AE) | 2 | 0.0 | 807,700 | **254.87** | 47.33 | 16.23 | 0.616 | 2 / 2 | 61.2% | 5.45 | 0.9330 |
| **`vae_beta1`** (Canonical VAE) | 2 | 1.0 | 807,700 | 256.09 | 6.43 | 16.12 | 0.606 | 2 / 2 | 60.9% | 0.49 | 0.9351 |
| **`vae_beta4`** (Disentangled $\beta$-VAE) | 2 | 4.0 | 807,700 | 257.54 | **4.52** | 16.01 | 0.595 | 2 / 2 | 59.1% | **0.14** | **0.9370** |
| **`vae_d16`** (16D Capacity VAE) | 16 | 1.0 | 829,232 | **221.06** | 16.74 | **19.75** | **0.771** | 14 / 16 | **78.0%** | 0.55 | 0.9223 |

**Key Generative Findings:**
- **Why $\beta = 0$ fails at generative sampling:** Without KL regularisation, the aggregate posterior covariance trace inflates to `32.03` (vs. `2.0` for $\mathcal{N}(0, I)$) with Wasserstein mismatch $W_2 = 5.45$, leaving unregularised "holes" inside $[-3, +3]$.
- **Rate-Distortion Trade-Off:** Increasing $\beta$ from $0 \to 1 \to 4$ monotonically tightens prior alignment ($W_2: 5.45 \to 0.49 \to 0.14$) and lowers KL ($47.33 \to 6.43 \to 4.52$ nats) at a modest distortion penalty ($+2.67$ nats BCE).
- **2D vs. 16D Capacity:** Expanding the bottleneck from 2D to 16D drops test BCE by $35.03$ nats and lifts PSNR by $+3.63$ dB, while two dimensions naturally experience posterior collapse (`14 / 16` active units).
- **Unsupervised OOD Detection:** Scoring samples via negative ELBO ($\text{BCE} + \text{KL}$) achieves **0.9351 AUROC** on `vae_beta1` (**1.000** on uniform noise and checkerboard, **0.999996** on inverted contrast, and **0.7402** on 90°-rotated garments).

---

## Repository Structure

```text
fashion-vae-latent-lab/
├── .github/workflows/ci.yml            # Runs ruff check and pytest on push/PR
├── artifacts/                          # Pre-trained NumPy weights & diagnostics (4.19 MB total)
├── src/vae_lab/
│   ├── config.py                       # Canonical 784-512-2 specs, class labels & model grid
│   ├── models/
│   │   ├── vae.py                      # Exact 807,700-param FashionVAE + beta-ELBO
│   │   ├── trainer.py                  # Deterministic CPU trainer + linear/cyclical KL warmup
│   │   └── numpy_decoder.py            # Pure-NumPy decoder (zero torch runtime dependency)
│   ├── analytics/
│   │   ├── manifold.py                 # 12x12 Uniform & Inverse-CDF Gaussian Quantile grids
│   │   ├── latent_ops.py               # LERP vs. SLERP morphing, centroids & vector arithmetic
│   │   └── diagnostics.py              # Rate-Distortion, PSNR/SSIM, Active Units, kNN & OOD AUROC
│   └── visualization/plots.py          # Reusable dark-theme Plotly chart builders
├── scripts/run_pipeline.py             # CLI offline trainer & artifact exporter
├── app/dashboard.py                    # 4-tab pure-NumPy Streamlit Latent Lab
├── notebooks/vae_latent_study.ipynb    # Executed study notebook
├── tests/                              # Deterministic unit & dashboard smoke tests
├── pyproject.toml
└── requirements.txt                    # Lightweight Streamlit Cloud deps (no PyTorch wheels)
```

---

## Quickstart

### 1. Local Development Setup

```bash
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1

pip install -e ".[dev]"
```

### 2. Run the Offline Training & Artifact Pipeline (Optional — Artifacts Are Already Committed)

```bash
python scripts/run_pipeline.py --epochs 15 --seed 42
```

### 3. Launch the Interactive Streamlit Latent Lab

```bash
streamlit run app/dashboard.py
```

### 4. Testing & Code Quality

```bash
ruff check .
pytest -v
```

---

## Deploying to Streamlit Community Cloud

1. Push this repository to GitHub (including the pre-trained `artifacts/` directory — total size **4.19 MB**).
2. In [share.streamlit.io](https://share.streamlit.io/), create a new app pointing to:
   - **Repository:** `<your-username>/fashion-vae-latent-lab`
   - **Main file path:** `app/dashboard.py`
   - **Python version:** `3.11` or `3.12`
3. Streamlit Community Cloud automatically installs `requirements.txt` (`numpy`, `pandas`, `pyarrow`, `scipy`, `plotly`, `streamlit` — **zero PyTorch wheels**), booting the pure-NumPy dashboard in under 1 second.
