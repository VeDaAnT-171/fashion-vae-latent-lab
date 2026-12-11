"""Unit tests for Rate-Distortion metrics, OOD AUROC, and committed artifact invariants."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from vae_lab.analytics.diagnostics import (
    compute_active_units,
    compute_knn_purity,
    compute_prior_mismatch,
    compute_psnr,
    compute_ssim,
    evaluate_ood_detection,
)
from vae_lab.config import ARTIFACTS_DIR, CANONICAL_PARAM_COUNT, FASHION_MNIST_CLASSES
from vae_lab.models.numpy_decoder import load_decoder_bundle


def test_image_quality_and_latent_metric_invariants() -> None:
    """PSNR, SSIM, active units, kNN purity, prior mismatch, and AUROC satisfy exact bounds."""
    rng = np.random.default_rng(42)
    imgs = rng.uniform(0.0, 1.0, size=(12, 28, 28)).astype(np.float32)

    assert compute_ssim(imgs, imgs) > 0.9999
    assert compute_psnr(imgs, imgs) >= 99.0

    # Separated 2-class latent clusters -> kNN purity == 1.0
    z_clusters = np.vstack(
        [
            rng.normal(-5.0, 0.1, size=(20, 2)),
            rng.normal(+5.0, 0.1, size=(20, 2)),
        ]
    )
    labels = np.array([0] * 20 + [1] * 20)
    assert compute_knn_purity(z_clusters, labels, n_neighbors=5) == 1.0

    # Active units: 1 active dim (var ~ 1.0) and 1 collapsed dim (var == 0.0)
    mu_mixed = np.column_stack([rng.normal(0.0, 1.0, size=200), np.zeros(200)])
    active_count, _ = compute_active_units(mu_mixed, threshold=0.01)
    assert active_count == 1

    # Prior mismatch is small for N(0, I) samples and larger for shifted/scaled samples
    mu_std = rng.normal(0.0, 0.2, size=(500, 2))
    logv_std = np.zeros_like(mu_std)
    mismatch_near = compute_prior_mismatch(mu_std, logv_std)
    mismatch_far = compute_prior_mismatch(mu_std + 4.0, logv_std - 3.0)
    assert mismatch_far["prior_kl_mismatch"] > mismatch_near["prior_kl_mismatch"]
    assert mismatch_far["prior_wasserstein2"] > mismatch_near["prior_wasserstein2"]

    # Well-separated OOD scores -> ROC-AUC == 1.0
    ood_res = evaluate_ood_detection(
        id_scores=np.linspace(100.0, 200.0, 50),
        ood_scores=np.linspace(300.0, 500.0, 50),
    )
    assert ood_res["roc_auc"] == 1.0


def test_committed_artifacts_exist_and_satisfy_schema_and_rd_invariants() -> None:
    """Validate pre-trained artifacts size, schema, OOD AUROC >= 0.85, and RD ordering."""
    expected_files = (
        "training_history.parquet",
        "benchmark_summary.json",
        "latent_projections.parquet",
        "decoders_fp16.npz",
        "class_centroids.json",
        "sample_reconstructions.npz",
    )
    total_bytes = 0
    for fname in expected_files:
        fpath = ARTIFACTS_DIR / fname
        assert fpath.exists(), f"Missing artifact: {fpath}"
        total_bytes += fpath.stat().st_size

    assert total_bytes < 12 * 1024 * 1024, f"Artifacts exceed 12 MB: {total_bytes} bytes"

    # Benchmark summary invariants
    summary = json.loads((ARTIFACTS_DIR / "benchmark_summary.json").read_text(encoding="utf-8"))
    models = summary["models"]
    for name in ("ae_beta0", "vae_beta1", "vae_beta4", "vae_d16"):
        assert name in models

    assert models["vae_beta1"]["param_count"] == CANONICAL_PARAM_COUNT
    assert models["vae_beta1"]["ood_roc_auc"] >= 0.85

    # Rate-Distortion ordering: higher beta shrinks KL (rate) and increases BCE (distortion)
    assert models["vae_beta4"]["test_kl"] < models["vae_beta1"]["test_kl"]
    assert models["vae_beta1"]["test_kl"] < models["ae_beta0"]["test_kl"]
    assert models["ae_beta0"]["test_bce"] < models["vae_beta1"]["test_bce"]
    assert models["vae_beta1"]["test_bce"] < models["vae_beta4"]["test_bce"]

    # 16D bottleneck improves reconstruction fidelity over 2D at beta=1
    assert models["vae_d16"]["test_bce"] < models["vae_beta1"]["test_bce"]

    # Training history parquet schema
    history_df = pd.read_parquet(ARTIFACTS_DIR / "training_history.parquet")
    assert len(history_df) == 60
    for col in ("model_name", "epoch", "train_bce", "train_kl", "test_bce", "test_kl"):
        assert col in history_df.columns
    assert not history_df.isna().any().any()

    # Latent projections parquet schema
    proj_df = pd.read_parquet(ARTIFACTS_DIR / "latent_projections.parquet")
    assert len(proj_df) == 9_000
    for col in ("model_name", "z1", "z2", "logv1", "logv2", "label", "bce", "kl"):
        assert col in proj_df.columns
    assert not proj_df.isna().any().any()

    # FP16 decoder bundle
    decoders = load_decoder_bundle(ARTIFACTS_DIR / "decoders_fp16.npz")
    assert set(decoders.keys()) == {"ae_beta0", "vae_beta1", "vae_beta4"}
    for dec in decoders.values():
        out = dec.decode(np.array([[0.0, 0.0]], dtype=np.float32))
        assert out.shape == (1, 28, 28)
        assert np.all((out >= 0.0) & (out <= 1.0))

    # Class centroids JSON schema
    centroids = json.loads((ARTIFACTS_DIR / "class_centroids.json").read_text(encoding="utf-8"))
    for model_name in ("ae_beta0", "vae_beta1", "vae_beta4"):
        assert set(centroids[model_name].keys()) == set(FASHION_MNIST_CLASSES)

    # Sample reconstructions NPZ schema
    with np.load(ARTIFACTS_DIR / "sample_reconstructions.npz", allow_pickle=False) as recon_npz:
        for required in (
            "showcase_originals",
            "recon_ae_beta0",
            "recon_vae_beta1",
            "recon_vae_beta4",
            "recon_vae_d16",
            "ood_gallery_images",
            "prototypical_images",
            "anomalous_images",
        ):
            assert required in recon_npz.files
