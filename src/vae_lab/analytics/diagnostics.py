"""Quantitative Rate-Distortion, latent geometry, prior mismatch, and OOD ELBO diagnostics."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import torch
from scipy.ndimage import uniform_filter
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.neighbors import NearestNeighbors
from torch.utils.data import DataLoader

from vae_lab.config import FASHION_MNIST_CLASSES, PROJECTION_SAMPLE_COUNT, SEED
from vae_lab.models.vae import FashionVAE, binary_cross_entropy, kl_divergence


def compute_psnr(x_true: np.ndarray, x_recon: np.ndarray) -> float:
    """Compute mean Peak Signal-to-Noise Ratio (dB) for images bounded in ``[0, 1]``."""
    true_arr = np.asarray(x_true, dtype=np.float64).reshape(len(x_true), -1)
    recon_arr = np.asarray(x_recon, dtype=np.float64).reshape(len(x_recon), -1)
    mse_per_img = np.mean((true_arr - recon_arr) ** 2, axis=1)
    psnr_per_img = 10.0 * np.log10(1.0 / np.maximum(mse_per_img, 1e-10))
    return float(np.mean(psnr_per_img))


def compute_ssim(
    x_true: np.ndarray,
    x_recon: np.ndarray,
    win_size: int = 7,
) -> float:
    """Compute mean Structural Similarity Index (SSIM) across ``(N, 28, 28)`` images in ``[0, 1]``.

    Parameters
    ----------
    x_true : np.ndarray
        Reference images of shape ``(N, 28, 28)`` or ``(N, 784)``.
    x_recon : np.ndarray
        Reconstructed images of matching count.
    win_size : int, default=7
        Local averaging window size.

    Returns
    -------
    float
        Mean SSIM across all samples in ``[-1, 1]`` (``1.0`` for identical images).
    """
    true_imgs = np.asarray(x_true, dtype=np.float64).reshape(-1, 28, 28)
    recon_imgs = np.asarray(x_recon, dtype=np.float64).reshape(-1, 28, 28)
    if true_imgs.shape != recon_imgs.shape:
        raise ValueError(f"Shape mismatch: {true_imgs.shape} vs {recon_imgs.shape}.")

    c1 = 0.01**2
    c2 = 0.03**2
    ssim_vals = np.empty(true_imgs.shape[0], dtype=np.float64)

    for idx in range(true_imgs.shape[0]):
        img1 = true_imgs[idx]
        img2 = recon_imgs[idx]
        mu1 = uniform_filter(img1, size=win_size)
        mu2 = uniform_filter(img2, size=win_size)
        mu1_sq = mu1 * mu1
        mu2_sq = mu2 * mu2
        mu1_mu2 = mu1 * mu2

        sigma1_sq = np.maximum(0.0, uniform_filter(img1 * img1, size=win_size) - mu1_sq)
        sigma2_sq = np.maximum(0.0, uniform_filter(img2 * img2, size=win_size) - mu2_sq)
        sigma12 = uniform_filter(img1 * img2, size=win_size) - mu1_mu2

        numerator = (2.0 * mu1_mu2 + c1) * (2.0 * sigma12 + c2)
        denominator = (mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2)
        ssim_map = numerator / np.maximum(denominator, 1e-12)
        ssim_vals[idx] = float(np.mean(ssim_map))

    return float(np.mean(ssim_vals))


def compute_active_units(
    mu: np.ndarray,
    threshold: float = 0.01,
) -> tuple[int, np.ndarray]:
    """Compute Burda et al. active latent units where ``Var_x(mu_j(x)) > threshold``."""
    mu_arr = np.asarray(mu, dtype=np.float64)
    variances = np.var(mu_arr, axis=0)
    active_count = int(np.sum(variances > threshold))
    return active_count, variances


def compute_knn_purity(
    z: np.ndarray,
    labels: np.ndarray,
    n_neighbors: int = 5,
) -> float:
    """Compute average class purity of ``k`` nearest neighbours in latent space."""
    z_arr = np.asarray(z, dtype=np.float64)
    labels_arr = np.asarray(labels, dtype=np.int64)
    if z_arr.shape[0] <= n_neighbors:
        raise ValueError("Need more samples than n_neighbors to compute kNN purity.")

    nn = NearestNeighbors(n_neighbors=n_neighbors + 1, metric="euclidean")
    nn.fit(z_arr)
    _, indices = nn.kneighbors(z_arr)
    neighbor_indices = indices[:, 1:]
    neighbor_labels = labels_arr[neighbor_indices]
    purity = np.mean(neighbor_labels == labels_arr[:, None])
    return float(purity)


def compute_prior_mismatch(
    mu: np.ndarray,
    logvar: np.ndarray,
) -> dict[str, float]:
    """Measure aggregate posterior ``q(z)`` mismatch against standard normal prior ``N(0, I)``.

    Uses the Law of Total Covariance: ``Cov(q(z)) = Cov_x(mu) + E_x[diag(sigma^2)]``,
    then computes the closed-form Gaussian KL divergence and 2-Wasserstein distance to ``N(0, I)``.
    """
    mu_arr = np.asarray(mu, dtype=np.float64)
    var_arr = np.exp(np.clip(np.asarray(logvar, dtype=np.float64), -30.0, 20.0))
    dim = mu_arr.shape[1]

    agg_mean = np.mean(mu_arr, axis=0)
    mean_cov = np.cov(mu_arr, rowvar=False) if mu_arr.shape[0] > 1 else np.zeros((dim, dim))
    mean_cov = np.atleast_2d(mean_cov)
    expected_post_cov = np.diag(np.mean(var_arr, axis=0))
    agg_cov = mean_cov + expected_post_cov + 1e-8 * np.eye(dim)

    sign, logdet = np.linalg.slogdet(agg_cov)
    if sign <= 0:
        logdet = float(np.sum(np.log(np.maximum(np.diag(agg_cov), 1e-8))))

    mean_norm_sq = float(np.sum(agg_mean**2))
    trace_cov = float(np.trace(agg_cov))
    kl_mismatch = max(0.0, 0.5 * (trace_cov + mean_norm_sq - dim - float(logdet)))

    eigvals = np.maximum(np.linalg.eigvalsh(agg_cov), 0.0)
    w2_sq = max(0.0, mean_norm_sq + trace_cov + dim - 2.0 * float(np.sum(np.sqrt(eigvals))))

    return {
        "aggregate_mean_norm": float(np.sqrt(mean_norm_sq)),
        "aggregate_cov_trace": trace_cov,
        "prior_kl_mismatch": float(kl_mismatch),
        "prior_wasserstein2": float(np.sqrt(w2_sq)),
    }


def generate_synthetic_ood_suite(
    clean_images: np.ndarray,
    samples_per_type: int = 500,
    seed: int = SEED,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate 4 synthetic OOD image cohorts for unsupervised ELBO anomaly benchmarking.

    OOD Categories:
    1. ``uniform_noise``: Uniform random pixel noise in ``[0, 1]``.
    2. ``inverted_garment``: Intensity-inverted Fashion-MNIST images (``1 - x``).
    3. ``rotated_90``: 90-degree rotated test garments.
    4. ``checkerboard``: High-frequency 2x2 alternating checkerboard textures.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        ``(ood_images, ood_types)`` of shapes ``(4*n, 28, 28)`` and ``(4*n,)``.
    """
    rng = np.random.default_rng(seed)
    clean_2d = np.asarray(clean_images, dtype=np.float32).reshape(-1, 28, 28)
    n_avail = clean_2d.shape[0]
    n_take = min(samples_per_type, n_avail)
    chosen_idx = rng.choice(n_avail, size=n_take, replace=False)
    base = clean_2d[chosen_idx]

    # 1. Uniform noise
    noise_imgs = rng.uniform(0.0, 1.0, size=(n_take, 28, 28)).astype(np.float32)

    # 2. Inverted-contrast garments
    inverted_imgs = np.clip(1.0 - base, 0.0, 1.0).astype(np.float32)

    # 3. 90-degree rotated garments
    rotated_imgs = np.rot90(base, k=1, axes=(1, 2)).copy().astype(np.float32)

    # 4. High-frequency checkerboards (2x2 or 4x4 block patterns with random phase/amplitude)
    yy, xx = np.meshgrid(np.arange(28), np.arange(28), indexing="ij")
    checker_imgs = np.empty((n_take, 28, 28), dtype=np.float32)
    for idx in range(n_take):
        block = 2 if idx % 2 == 0 else 4
        phase = idx % 2
        pattern = (((yy // block) + (xx // block) + phase) % 2).astype(np.float32)
        amp = rng.uniform(0.75, 1.0)
        checker_imgs[idx] = np.clip(pattern * amp, 0.0, 1.0)

    ood_images = np.concatenate(
        [noise_imgs, inverted_imgs, rotated_imgs, checker_imgs],
        axis=0,
    )
    ood_types = np.concatenate(
        [
            np.full(n_take, "uniform_noise", dtype=object),
            np.full(n_take, "inverted_garment", dtype=object),
            np.full(n_take, "rotated_90", dtype=object),
            np.full(n_take, "checkerboard", dtype=object),
        ]
    )
    return ood_images, ood_types


def score_elbo_components(
    model: FashionVAE,
    images: np.ndarray,
    device: torch.device,
    batch_size: int = 256,
) -> dict[str, np.ndarray]:
    """Compute per-sample ``mu``, ``logvar``, ``bce``, ``kl``, and ``neg_elbo`` arrays."""
    model.eval()
    img_arr = np.asarray(images, dtype=np.float32).reshape(-1, 784)
    n_samples = img_arr.shape[0]

    mus: list[np.ndarray] = []
    logvars: list[np.ndarray] = []
    bces: list[np.ndarray] = []
    kls: list[np.ndarray] = []
    recons: list[np.ndarray] = []

    with torch.no_grad():
        for start in range(0, n_samples, batch_size):
            batch_np = img_arr[start : start + batch_size]
            batch_t = torch.from_numpy(batch_np).to(device)
            recon_x, logits, mu, logvar = model.forward_with_logits(batch_t, deterministic=True)
            bce = binary_cross_entropy(recon_x=recon_x, x=batch_t, logits=logits)
            kl = kl_divergence(mu=mu, logvar=logvar)

            mus.append(mu.cpu().numpy())
            logvars.append(logvar.cpu().numpy())
            bces.append(bce.cpu().numpy())
            kls.append(kl.cpu().numpy())
            recons.append(recon_x.cpu().numpy().reshape(-1, 28, 28))

    mu_all = np.concatenate(mus, axis=0)
    logvar_all = np.concatenate(logvars, axis=0)
    bce_all = np.concatenate(bces, axis=0)
    kl_all = np.concatenate(kls, axis=0)
    recon_all = np.concatenate(recons, axis=0)
    return {
        "mu": mu_all,
        "logvar": logvar_all,
        "bce": bce_all,
        "kl": kl_all,
        "neg_elbo": bce_all + kl_all,
        "recon": recon_all,
    }


def evaluate_ood_detection(
    id_scores: np.ndarray,
    ood_scores: np.ndarray,
    ood_types: np.ndarray | None = None,
) -> dict[str, Any]:
    """Evaluate unsupervised negative-ELBO OOD ROC-AUC overall and per OOD category.

    Parameters
    ----------
    id_scores : np.ndarray
        Negative ELBO scores for clean In-Distribution test samples.
    ood_scores : np.ndarray
        Negative ELBO scores for Out-of-Distribution samples.
    ood_types : np.ndarray | None, optional
        Category labels corresponding to ``ood_scores``.

    Returns
    -------
    dict[str, Any]
        Overall ``roc_auc``, sampled ``fpr``/``tpr`` ROC curve arrays, and per-type AUROCs.
    """
    id_arr = np.asarray(id_scores, dtype=np.float64)
    ood_arr = np.asarray(ood_scores, dtype=np.float64)
    y_true = np.concatenate(
        [np.zeros_like(id_arr, dtype=np.int64), np.ones_like(ood_arr, dtype=np.int64)]
    )
    y_score = np.concatenate([id_arr, ood_arr])

    overall_auc = float(roc_auc_score(y_true, y_score))
    fpr, tpr, _ = roc_curve(y_true, y_score)

    # Downsample ROC curve to <= 120 points for compact JSON storage.
    if len(fpr) > 120:
        idx = np.linspace(0, len(fpr) - 1, 120, dtype=int)
        fpr = fpr[idx]
        tpr = tpr[idx]

    per_type_auc: dict[str, float] = {}
    if ood_types is not None:
        ood_types_arr = np.asarray(ood_types)
        for cat in np.unique(ood_types_arr):
            mask = ood_types_arr == cat
            cat_y = np.concatenate(
                [np.zeros_like(id_arr, dtype=np.int64), np.ones(int(np.sum(mask)), dtype=np.int64)]
            )
            cat_scores = np.concatenate([id_arr, ood_arr[mask]])
            per_type_auc[str(cat)] = float(roc_auc_score(cat_y, cat_scores))

    return {
        "roc_auc": overall_auc,
        "fpr": [float(v) for v in fpr],
        "tpr": [float(v) for v in tpr],
        "per_type_auc": per_type_auc,
    }


def extract_loader_arrays(loader: DataLoader) -> tuple[np.ndarray, np.ndarray]:
    """Collect full ``(images, labels)`` NumPy arrays from a PyTorch DataLoader."""
    imgs: list[np.ndarray] = []
    lbls: list[np.ndarray] = []
    for batch_x, batch_y in loader:
        imgs.append(batch_x.numpy().reshape(-1, 28, 28))
        lbls.append(batch_y.numpy())
    return np.concatenate(imgs, axis=0), np.concatenate(lbls, axis=0)


def build_stratified_sample_indices(
    labels: np.ndarray,
    total_samples: int = PROJECTION_SAMPLE_COUNT,
    seed: int = SEED,
) -> np.ndarray:
    """Select stratified test-set indices balanced across all Fashion-MNIST classes."""
    rng = np.random.default_rng(seed)
    labels_arr = np.asarray(labels, dtype=np.int64)
    unique_classes = np.unique(labels_arr)
    per_class = total_samples // len(unique_classes)
    chosen: list[np.ndarray] = []

    for cls_id in unique_classes:
        cls_indices = np.where(labels_arr == cls_id)[0]
        take = min(per_class, len(cls_indices))
        picked = rng.choice(cls_indices, size=take, replace=False)
        chosen.append(picked)

    merged = np.concatenate(chosen)
    rng.shuffle(merged)
    return merged.astype(np.int64)


def evaluate_model_diagnostics(
    model_name: str,
    display_name: str,
    beta: float,
    model: FashionVAE,
    test_images: np.ndarray,
    test_labels: np.ndarray,
    ood_images: np.ndarray,
    ood_types: np.ndarray,
    stratified_indices: np.ndarray,
    device: torch.device,
) -> tuple[dict[str, Any], pd.DataFrame, dict[str, np.ndarray]]:
    """Run complete Rate-Distortion, latent geometry, and OOD evaluation for one model.

    Returns
    -------
    tuple[dict[str, Any], pd.DataFrame, dict[str, np.ndarray]]
        ``(summary_metrics, projection_df, full_test_outputs)``.
    """
    id_out = score_elbo_components(model=model, images=test_images, device=device)
    ood_out = score_elbo_components(model=model, images=ood_images, device=device)

    mean_bce = float(np.mean(id_out["bce"]))
    mean_kl = float(np.mean(id_out["kl"]))
    mean_elbo = float(mean_bce + beta * mean_kl)
    mean_mse = float(np.mean((test_images - id_out["recon"]) ** 2))
    psnr = compute_psnr(test_images, id_out["recon"])
    ssim = compute_ssim(test_images, id_out["recon"])
    active_units, unit_vars = compute_active_units(id_out["mu"], threshold=0.01)
    knn_purity = compute_knn_purity(id_out["mu"], test_labels, n_neighbors=5)
    prior_stats = compute_prior_mismatch(id_out["mu"], id_out["logvar"])
    ood_eval = evaluate_ood_detection(
        id_scores=id_out["neg_elbo"],
        ood_scores=ood_out["neg_elbo"],
        ood_types=ood_types,
    )

    summary = {
        "model_name": model_name,
        "display_name": display_name,
        "latent_dim": int(model.latent_dim),
        "hidden_dim": int(model.hidden_dim),
        "beta": float(beta),
        "param_count": int(model.count_parameters()),
        "test_bce": mean_bce,
        "test_kl": mean_kl,
        "test_beta_elbo": mean_elbo,
        "test_mse": mean_mse,
        "psnr_db": psnr,
        "ssim": ssim,
        "active_units": active_units,
        "active_unit_variances": [float(v) for v in unit_vars],
        "knn_purity_5": knn_purity,
        **prior_stats,
        "ood_roc_auc": ood_eval["roc_auc"],
        "ood_per_type_auc": ood_eval["per_type_auc"],
        "ood_roc_fpr": ood_eval["fpr"],
        "ood_roc_tpr": ood_eval["tpr"],
        "id_neg_elbo_mean": float(np.mean(id_out["neg_elbo"])),
        "id_neg_elbo_std": float(np.std(id_out["neg_elbo"])),
        "ood_neg_elbo_mean": float(np.mean(ood_out["neg_elbo"])),
        "ood_neg_elbo_std": float(np.std(ood_out["neg_elbo"])),
    }

    proj_df = pd.DataFrame()
    if model.latent_dim == 2:
        idx = stratified_indices
        mu_sub = id_out["mu"][idx]
        logv_sub = id_out["logvar"][idx]
        lbl_sub = test_labels[idx]
        sigma_sq = np.exp(np.clip(logv_sub, -30.0, 20.0))
        proj_df = pd.DataFrame(
            {
                "model_name": model_name,
                "test_index": idx.astype(np.int32),
                "z1": mu_sub[:, 0].astype(np.float32),
                "z2": mu_sub[:, 1].astype(np.float32),
                "logv1": logv_sub[:, 0].astype(np.float32),
                "logv2": logv_sub[:, 1].astype(np.float32),
                "sigma_norm": np.sqrt(sigma_sq[:, 0] + sigma_sq[:, 1]).astype(np.float32),
                "label": lbl_sub.astype(np.int16),
                "class_name": [FASHION_MNIST_CLASSES[int(c)] for c in lbl_sub],
                "bce": id_out["bce"][idx].astype(np.float32),
                "kl": id_out["kl"][idx].astype(np.float32),
                "neg_elbo": id_out["neg_elbo"][idx].astype(np.float32),
            }
        )

    return summary, proj_df, {"id": id_out, "ood": ood_out}
