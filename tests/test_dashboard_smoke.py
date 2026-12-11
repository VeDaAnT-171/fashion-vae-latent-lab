"""Headless smoke tests for Plotly visualisations and the pure-NumPy Streamlit dashboard."""

from __future__ import annotations

import json
import subprocess
import sys

import numpy as np
import pandas as pd

from vae_lab.analytics.latent_ops import decode_arithmetic, morph_latent_path
from vae_lab.analytics.manifold import synthesize_manifold_mosaic
from vae_lab.config import ARTIFACTS_DIR
from vae_lab.models.numpy_decoder import load_decoder_bundle
from vae_lab.visualization.plots import (
    plot_arithmetic_panel,
    plot_elbo_gallery,
    plot_latent_atlas,
    plot_manifold_mosaic,
    plot_morph_strip,
    plot_ood_histogram,
    plot_ood_roc_curves,
    plot_rate_distortion_frontier,
    plot_reconstruction_comparison,
    plot_single_garment,
    plot_training_dynamics,
    plot_uncertainty_map,
)


def test_all_plotly_chart_builders_render_without_error() -> None:
    """Exercise every Plotly chart builder against committed pre-trained artifacts."""
    decoders = load_decoder_bundle(ARTIFACTS_DIR / "decoders_fp16.npz")
    summary = json.loads((ARTIFACTS_DIR / "benchmark_summary.json").read_text(encoding="utf-8"))
    centroids = json.loads((ARTIFACTS_DIR / "class_centroids.json").read_text(encoding="utf-8"))
    history_df = pd.read_parquet(ARTIFACTS_DIR / "training_history.parquet")
    proj_df = pd.read_parquet(ARTIFACTS_DIR / "latent_projections.parquet")

    sub_proj = proj_df[proj_df["model_name"] == "vae_beta1"]
    grid = synthesize_manifold_mosaic(decoders["vae_beta1"], grid_size=12, mode="quantile")
    fig_mosaic = plot_manifold_mosaic(grid.mosaic, grid.z1_axis, grid.z2_axis, mode="quantile")
    assert len(fig_mosaic.data) == 1

    z_a = np.asarray(centroids["vae_beta1"]["Trouser"]["mean"], dtype=np.float32)
    z_b = np.asarray(centroids["vae_beta1"]["Dress"]["mean"], dtype=np.float32)
    path, frames = morph_latent_path(decoders["vae_beta1"], z_a, z_b, steps=8, mode="slerp")
    fig_atlas = plot_latent_atlas(
        sub_proj,
        centroids=centroids["vae_beta1"],
        highlight_point=(0.0, 0.0),
        trajectory=path,
    )
    assert len(fig_atlas.data) >= 10

    fig_single = plot_single_garment(decoders["vae_beta1"].decode(np.array([0.0, 0.0]))[0])
    assert len(fig_single.data) == 1

    fig_morph = plot_morph_strip(frames, path, "Trouser", "Dress", mode="slerp")
    assert len(fig_morph.data) == 8

    arith = decode_arithmetic(
        decoders["vae_beta1"], centroids["vae_beta1"], "Ankle boot", "Sandal", "Sneaker"
    )
    fig_arith = plot_arithmetic_panel(arith, "Ankle boot", "Sandal", "Sneaker")
    assert len(fig_arith.data) == 4

    fig_dyn = plot_training_dynamics(history_df)
    assert len(fig_dyn.data) == 8

    fig_rd = plot_rate_distortion_frontier(summary["models"])
    assert len(fig_rd.data) == 5

    fig_unc = plot_uncertainty_map(sub_proj)
    assert len(fig_unc.data) >= 1

    fig_roc = plot_ood_roc_curves(summary["models"])
    assert len(fig_roc.data) == 5

    with np.load(ARTIFACTS_DIR / "sample_reconstructions.npz", allow_pickle=False) as recons:
        fig_rec = plot_reconstruction_comparison(
            recons["showcase_originals"],
            {
                "ae_beta0": recons["recon_ae_beta0"],
                "vae_beta1": recons["recon_vae_beta1"],
                "vae_beta4": recons["recon_vae_beta4"],
                "vae_d16": recons["recon_vae_d16"],
            },
            recons["showcase_labels"],
        )
        assert len(fig_rec.data) == 30

        fig_hist = plot_ood_histogram(
            recons["id_neg_elbo_vae_beta1"],
            recons["ood_neg_elbo_vae_beta1"],
            recons["ood_types"],
            "Standard VAE (β=1.0)",
        )
        assert len(fig_hist.data) == 5

        fig_gal = plot_elbo_gallery(
            recons["prototypical_images"],
            [str(i) for i in recons["prototypical_labels"]],
            recons["prototypical_scores"],
            title="Test Gallery",
        )
        assert len(fig_gal.data) == 8


def test_streamlit_dashboard_smoke_and_zero_torch_import() -> None:
    """AppTest boots app/dashboard.py cleanly and exercises interactive controls with zero torch."""
    script = (
        "import sys; "
        "from streamlit.testing.v1 import AppTest; "
        "at = AppTest.from_file('app/dashboard.py', default_timeout=30); "
        "at.run(); "
        "assert not at.exception, f'Dashboard exception: {at.exception}'; "
        "assert not at.error, f'Dashboard error: {at.error}'; "
        "at.selectbox[0].set_value('ae_beta0').run(); "
        "assert not at.exception, f'Model switch exception: {at.exception}'; "
        "at.button[0].click().run(); "
        "at.button[1].click().run(); "
        "assert not at.exception, f'Callback exception: {at.exception}'; "
        "assert 'torch' not in sys.modules, 'torch must not be imported by Streamlit app'; "
        "assert 'torchvision' not in sys.modules, 'torchvision must not be imported'"
    )
    proc = subprocess.run(
        [sys.executable, "-c", script],
        check=False,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
