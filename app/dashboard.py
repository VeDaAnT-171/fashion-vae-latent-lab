"""Thin, pure-NumPy Streamlit Latent Lab for 2D Fashion-MNIST Variational Autoencoders."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import streamlit as st

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _PROJECT_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from vae_lab.analytics.latent_ops import (  # noqa: E402
    decode_arithmetic,
    find_nearest_samples,
    morph_latent_path,
)
from vae_lab.analytics.manifold import synthesize_manifold_mosaic  # noqa: E402
from vae_lab.config import (  # noqa: E402
    ARTIFACTS_DIR,
    FASHION_MNIST_CLASSES,
    MANIFOLD_GRID_SIZE,
    TWO_D_MODEL_NAMES,
)
from vae_lab.models.numpy_decoder import NumpyDecoder, load_decoder_bundle  # noqa: E402
from vae_lab.visualization.plots import (  # noqa: E402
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

st.set_page_config(
    page_title="2D Latent Fashion VAE Lab",
    page_icon="🧥",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
        .stApp {
            background-color: #0B1120;
            color: #E2E8F0;
        }
        .block-container {
            padding-top: 1.25rem;
            padding-bottom: 1.5rem;
            max-width: 1460px;
        }
        div[data-testid="stMetric"] {
            background: linear-gradient(145deg, #111827, #0F172A);
            border: 1px solid rgba(148, 163, 184, 0.18);
            border-radius: 10px;
            padding: 0.65rem 0.85rem;
        }
        div[data-testid="stMetricValue"] {
            font-size: 1.28rem;
            color: #F8FAFC;
        }
        div[data-testid="stMetricLabel"] {
            font-size: 0.78rem;
            color: #94A3B8;
        }
        .lab-header {
            display: flex;
            flex-wrap: wrap;
            justify-content: space-between;
            align-items: center;
            border-bottom: 1px solid rgba(148, 163, 184, 0.18);
            padding-bottom: 0.65rem;
            margin-bottom: 0.85rem;
        }
        .lab-title {
            font-size: 1.6rem;
            font-weight: 700;
            color: #F8FAFC;
            margin: 0;
        }
        .lab-subtitle {
            font-size: 0.88rem;
            color: #94A3B8;
            margin: 0.15rem 0 0 0;
        }
        .runtime-badge {
            background: rgba(56, 189, 248, 0.12);
            border: 1px solid rgba(56, 189, 248, 0.35);
            color: #7DD3FC;
            border-radius: 999px;
            padding: 0.3rem 0.8rem;
            font-size: 0.78rem;
            font-weight: 600;
        }
        div[data-testid="stForm"] {
            background: #111827;
            border: 1px solid rgba(148, 163, 184, 0.18);
            border-radius: 10px;
            padding: 0.75rem 0.9rem;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def _load_decoders() -> dict[str, NumpyDecoder]:
    return load_decoder_bundle(ARTIFACTS_DIR / "decoders_fp16.npz")


@st.cache_data
def _load_summary() -> dict[str, Any]:
    return json.loads((ARTIFACTS_DIR / "benchmark_summary.json").read_text(encoding="utf-8"))


@st.cache_data
def _load_centroids() -> dict[str, dict[str, Any]]:
    return json.loads((ARTIFACTS_DIR / "class_centroids.json").read_text(encoding="utf-8"))


@st.cache_data
def _load_history() -> pd.DataFrame:
    return pd.read_parquet(ARTIFACTS_DIR / "training_history.parquet")


@st.cache_data
def _load_projections() -> pd.DataFrame:
    return pd.read_parquet(ARTIFACTS_DIR / "latent_projections.parquet")


@st.cache_data
def _load_recons() -> dict[str, np.ndarray]:
    with np.load(ARTIFACTS_DIR / "sample_reconstructions.npz", allow_pickle=False) as data:
        return {key: data[key] for key in data.files}


def _model_label_map(models_meta: dict[str, dict[str, Any]]) -> dict[str, str]:
    return {name: models_meta[name]["display_name"] for name in TWO_D_MODEL_NAMES}


def _init_session_state(centroids: dict[str, dict[str, Any]]) -> None:
    default_pt = centroids["vae_beta1"]["Ankle boot"]["mean"]
    if "dream_z1" not in st.session_state:
        st.session_state["dream_z1"] = float(np.clip(default_pt[0], -3.0, 3.0))
    if "dream_z2" not in st.session_state:
        st.session_state["dream_z2"] = float(np.clip(default_pt[1], -3.0, 3.0))
    if "dream_rng_counter" not in st.session_state:
        st.session_state["dream_rng_counter"] = 100


def _set_dream_coords(z1: float, z2: float) -> None:
    st.session_state["dream_z1"] = float(np.clip(z1, -3.0, 3.0))
    st.session_state["dream_z2"] = float(np.clip(z2, -3.0, 3.0))


def _sample_prior_callback() -> None:
    seed = int(st.session_state["dream_rng_counter"])
    st.session_state["dream_rng_counter"] = seed + 1
    rng = np.random.default_rng(seed)
    z = rng.normal(0.0, 1.0, size=2)
    _set_dream_coords(float(z[0]), float(z[1]))


def _jump_centroid_callback(centroids_for_model: dict[str, Any], class_key: str) -> None:
    mean_xy = centroids_for_model[class_key]["mean"]
    _set_dream_coords(float(mean_xy[0]), float(mean_xy[1]))


def _render_header() -> None:
    st.markdown(
        """
        <div class="lab-header">
            <div>
                <h1 class="lab-title">2D Latent Fashion VAE Lab</h1>
                <p class="lab-subtitle">
                    Probabilistic Generation · β-VAE Rate-Distortion · Pure-NumPy Live Explorer
                </p>
            </div>
            <span class="runtime-badge">⚡ Pure-NumPy Decoder Runtime · 0 PyTorch Deps</span>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_tab_manifold(
    decoders: dict[str, NumpyDecoder],
    summary: dict[str, Any],
    centroids: dict[str, dict[str, Any]],
    proj_df: pd.DataFrame,
) -> None:
    models_meta = summary["models"]
    label_map = _model_label_map(models_meta)

    with st.form("manifold_controls_form"):
        c1, c2, c3, c4 = st.columns([1.4, 1.2, 0.9, 0.8])
        with c1:
            selected_model = st.selectbox(
                "2D Generative Model",
                options=list(TWO_D_MODEL_NAMES),
                format_func=lambda k: label_map[k],
                index=0,
            )
        with c2:
            grid_mode_label = st.radio(
                "Manifold Sampling Grid",
                options=["Gaussian Quantile (Inverse-CDF)", "Uniform [-3, 3]"],
                horizontal=True,
            )
        with c3:
            show_centroids = st.checkbox("Overlay Class Centroids", value=True)
        with c4:
            st.write("")
            st.form_submit_button("Render 144-Garment Manifold", width="stretch")

    grid_mode = "quantile" if "Quantile" in grid_mode_label else "uniform"
    active_stats = models_meta[selected_model]
    active_decoder = decoders[selected_model]
    active_proj = proj_df[proj_df["model_name"] == selected_model]

    t0 = time.perf_counter()
    manifold = synthesize_manifold_mosaic(
        decoder=active_decoder,
        grid_size=MANIFOLD_GRID_SIZE,
        mode=grid_mode,
    )
    decode_ms = (time.perf_counter() - t0) * 1000.0

    # Top KPI ribbon
    k1, k2, k3, k4, k5, k6 = st.columns(6)
    k1.metric("Latent Dimension", f"{active_stats['latent_dim']}D", "784 → 512 → 2")
    k2.metric("Parameters", f"{active_stats['param_count']:,}", "Exact MLP")
    k3.metric("Synthesised Grid", "144 Garments", f"12×12 in {decode_ms:.2f} ms")
    k4.metric(
        "Test BCE / KL",
        f"{active_stats['test_bce']:.1f} / {active_stats['test_kl']:.2f}",
        "Distortion / Rate (nats)",
    )
    k5.metric(
        "2D kNN Purity",
        f"{active_stats['knn_purity_5'] * 100:.1f}%",
        "k = 5 neighbours",
    )
    k6.metric(
        "OOD ROC-AUC",
        f"{active_stats['ood_roc_auc']:.4f}",
        f"Prior W₂ = {active_stats['prior_wasserstein2']:.2f}",
    )

    left_col, right_col = st.columns([1.02, 1.0], gap="medium")
    with left_col:
        mosaic_title = (
            f"12×12 Synthesised Fashion Manifold — {label_map[selected_model]} "
            f"({decode_ms:.2f} ms NumPy)"
        )
        fig_mosaic = plot_manifold_mosaic(
            mosaic=manifold.mosaic,
            z1_axis=manifold.z1_axis,
            z2_axis=manifold.z2_axis,
            mode=grid_mode,
            title=mosaic_title,
        )
        st.plotly_chart(fig_mosaic, theme=None, width="stretch")

    with right_col:
        fig_atlas = plot_latent_atlas(
            proj_df=active_proj,
            centroids=centroids[selected_model] if show_centroids else None,
            show_prior_rings=True,
            title=f"2D Latent Space Atlas (3,000 Test Garments) — {label_map[selected_model]}",
        )
        st.plotly_chart(fig_atlas, theme=None, width="stretch")

    if selected_model == "ae_beta0":
        w2_val = active_stats["prior_wasserstein2"]
        st.info(
            "**Why β = 0.0 leaves latent holes:** Without KL regularisation, the encoder expands "
            f"coordinates beyond the 3σ ring (Prior W₂ = {w2_val:.2f}), "
            "leaving empty gaps inside [−3, +3] where the decoder produces fractured shapes."
        )
    elif selected_model == "vae_beta4":
        st.info(
            "**High-KL β-VAE (β = 4.0):** Stronger bottleneck compresses KL to "
            f"{active_stats['test_kl']:.2f} nats (Prior W₂ = "
            f"{active_stats['prior_wasserstein2']:.2f}), "
            "producing ultra-smooth prior coverage at the cost of softer garment edges."
        )
    else:
        st.info(
            "**Canonical Standard VAE (β = 1.0):** Balances distortion and rate so all 10 garment "
            f"categories pack inside N(0, I) (Prior W₂ = {active_stats['prior_wasserstein2']:.2f}),"
            " enabling crisp sampling across every cell of the 12×12 manifold."
        )


def _render_tab_dream_lab(
    decoders: dict[str, NumpyDecoder],
    summary: dict[str, Any],
    centroids: dict[str, dict[str, Any]],
    proj_df: pd.DataFrame,
    recons: dict[str, np.ndarray],
) -> None:
    models_meta = summary["models"]
    label_map = _model_label_map(models_meta)

    selected_model = st.selectbox(
        "Active Pure-NumPy Decoder",
        options=list(TWO_D_MODEL_NAMES),
        format_func=lambda k: label_map[k],
        index=0,
        key="dream_model_select",
    )
    active_decoder = decoders[selected_model]
    active_centroids = centroids[selected_model]
    active_proj = proj_df[proj_df["model_name"] == selected_model]

    # Quick-jump controls row
    q1, q2, q3, q4 = st.columns([1.3, 0.9, 0.9, 0.7])
    with q1:
        jump_class = st.selectbox(
            "Centroid Quick-Jump Class",
            options=list(FASHION_MNIST_CLASSES),
            index=9,
            label_visibility="collapsed",
        )
    with q2:
        st.button(
            "Jump to Class Centroid",
            on_click=_jump_centroid_callback,
            args=(active_centroids, jump_class),
            width="stretch",
        )
    with q3:
        st.button(
            "Sample z ~ N(0, I)",
            on_click=_sample_prior_callback,
            width="stretch",
        )
    with q4:
        st.button(
            "Reset (0, 0)",
            on_click=_set_dream_coords,
            args=(0.0, 0.0),
            width="stretch",
        )

    with st.form("dream_probe_form"):
        s1, s2, s3 = st.columns([1.3, 1.3, 0.8])
        with s1:
            z1_val = st.slider(
                "Latent Coordinate z₁",
                min_value=-3.0,
                max_value=3.0,
                value=float(st.session_state["dream_z1"]),
                step=0.05,
            )
        with s2:
            z2_val = st.slider(
                "Latent Coordinate z₂",
                min_value=-3.0,
                max_value=3.0,
                value=float(st.session_state["dream_z2"]),
                step=0.05,
            )
        with s3:
            st.write("")
            submitted_probe = st.form_submit_button("Decode (z₁, z₂)", width="stretch")

    if submitted_probe:
        _set_dream_coords(z1_val, z2_val)

    cur_z = np.array([st.session_state["dream_z1"], st.session_state["dream_z2"]], dtype=np.float32)
    t0 = time.perf_counter()
    dream_img = active_decoder.decode(cur_z)[0]
    dream_ms = (time.perf_counter() - t0) * 1000.0

    # Nearest real Fashion-MNIST neighbours from stratified 3,000 test bank
    z_bank = active_proj[["z1", "z2"]].to_numpy(dtype=np.float32)
    labels_bank = active_proj["label"].to_numpy(dtype=np.int64)
    strat_imgs = recons["stratified_images_u8"].astype(np.float32) / 255.0
    neighbours = find_nearest_samples(cur_z, z_bank, labels_bank, top_k=5)

    col_synth, col_nbrs, col_map = st.columns([0.9, 1.05, 1.25], gap="medium")
    with col_synth:
        fig_dream = plot_single_garment(
            dream_img,
            title=f"Decoded ({cur_z[0]:+.2f}, {cur_z[1]:+.2f}) · {dream_ms:.3f} ms",
            height=330,
        )
        st.plotly_chart(fig_dream, theme=None, width="stretch")
        st.caption(
            f"Live pure-NumPy forward pass (`2 → 512 → 784`) completed in **{dream_ms:.3f} ms**."
        )

    with col_nbrs:
        st.markdown("##### Nearest Real Fashion-MNIST Neighbours")
        nbr_cols = st.columns(5)
        for idx, nbr in enumerate(neighbours):
            with nbr_cols[idx]:
                st.image(
                    strat_imgs[nbr["bank_index"]],
                    caption=f"{nbr['class_name'].split('/')[0]}\nd={nbr['distance']:.2f}",
                    clamp=True,
                    width="stretch",
                )
        st.caption(
            "Retrieved from the 3,000-sample stratified test bank encoded by "
            f"**{label_map[selected_model]}**."
        )

    # Morphing & Vector Arithmetic section
    st.markdown("---")
    morph_col, arith_col = st.columns([1.15, 1.0], gap="medium")

    with morph_col:
        with st.form("morph_form"):
            m1, m2, m3, m4 = st.columns([1.0, 1.0, 0.85, 0.85])
            with m1:
                morph_start = st.selectbox(
                    "Start Class",
                    options=list(FASHION_MNIST_CLASSES),
                    index=1,  # Trouser
                )
            with m2:
                morph_end = st.selectbox(
                    "End Class",
                    options=list(FASHION_MNIST_CLASSES),
                    index=3,  # Dress
                )
            with m3:
                interp_mode = st.radio("Path", options=["slerp", "lerp"], horizontal=True)
            with m4:
                st.write("")
                st.form_submit_button("Morph 8 Steps", width="stretch")

        z_start = np.asarray(active_centroids[morph_start]["mean"], dtype=np.float32)
        z_end = np.asarray(active_centroids[morph_end]["mean"], dtype=np.float32)
        morph_path, morph_frames = morph_latent_path(
            active_decoder,
            z_start=z_start,
            z_end=z_end,
            steps=8,
            mode=interp_mode,
        )
        fig_morph = plot_morph_strip(
            morph_frames,
            morph_path,
            start_label=morph_start,
            end_label=morph_end,
            mode=interp_mode,
            height=225,
        )
        st.plotly_chart(fig_morph, theme=None, width="stretch")

    with arith_col:
        with st.form("arithmetic_form"):
            a1, a2, a3, a4 = st.columns([1.0, 1.0, 1.0, 0.9])
            with a1:
                cls_a = st.selectbox("Class A (+)", options=list(FASHION_MNIST_CLASSES), index=9)
            with a2:
                cls_b = st.selectbox("Class B (−)", options=list(FASHION_MNIST_CLASSES), index=5)
            with a3:
                cls_c = st.selectbox("Class C (+)", options=list(FASHION_MNIST_CLASSES), index=7)
            with a4:
                st.write("")
                st.form_submit_button("Compute A−B+C", width="stretch")

        arith = decode_arithmetic(active_decoder, active_centroids, cls_a, cls_b, cls_c)
        fig_arith = plot_arithmetic_panel(arith, cls_a, cls_b, cls_c, height=225)
        st.plotly_chart(fig_arith, theme=None, width="stretch")

    with col_map:
        fig_probe_map = plot_latent_atlas(
            proj_df=active_proj,
            centroids=active_centroids,
            highlight_point=(float(cur_z[0]), float(cur_z[1])),
            trajectory=morph_path,
            trajectory_label=f"{interp_mode.upper()} Morph",
            show_prior_rings=True,
            title="Live Crosshair & Morph Trajectory on 2D Atlas",
            height=360,
        )
        st.plotly_chart(fig_probe_map, theme=None, width="stretch")


def _render_tab_rate_distortion(
    summary: dict[str, Any],
    history_df: pd.DataFrame,
    recons: dict[str, np.ndarray],
) -> None:
    models_meta = summary["models"]

    top_left, top_right = st.columns([1.25, 1.0], gap="medium")
    with top_left:
        st.plotly_chart(plot_training_dynamics(history_df, height=380), theme=None, width="stretch")
    with top_right:
        st.plotly_chart(
            plot_rate_distortion_frontier(models_meta, height=380),
            theme=None,
            width="stretch",
        )

    rows = []
    for name in ("ae_beta0", "vae_beta1", "vae_beta4", "vae_d16"):
        m = models_meta[name]
        rows.append(
            {
                "Model": m["display_name"],
                "Latent Dim": m["latent_dim"],
                "β": m["beta"],
                "Parameters": f"{m['param_count']:,}",
                "Test BCE (nats)": round(m["test_bce"], 2),
                "Test KL (nats)": round(m["test_kl"], 2),
                "PSNR (dB)": round(m["psnr_db"], 2),
                "SSIM": round(m["ssim"], 4),
                "Active Units": f"{m['active_units']} / {m['latent_dim']}",
                "5-NN Purity": f"{m['knn_purity_5'] * 100:.1f}%",
                "Prior W₂": round(m["prior_wasserstein2"], 3),
                "OOD AUROC": round(m["ood_roc_auc"], 4),
            }
        )
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

    originals = recons["showcase_originals"]
    labels = recons["showcase_labels"]
    recons_by_model = {
        "ae_beta0": recons["recon_ae_beta0"],
        "vae_beta1": recons["recon_vae_beta1"],
        "vae_beta4": recons["recon_vae_beta4"],
        "vae_d16": recons["recon_vae_d16"],
    }
    st.plotly_chart(
        plot_reconstruction_comparison(originals, recons_by_model, labels, height=430),
        theme=None,
        width="stretch",
    )


def _render_tab_ood(
    summary: dict[str, Any],
    proj_df: pd.DataFrame,
    recons: dict[str, np.ndarray],
) -> None:
    models_meta = summary["models"]
    label_map = _model_label_map(models_meta)

    c_sel, c_info = st.columns([1.0, 2.2])
    with c_sel:
        selected_model = st.selectbox(
            "Inspect Uncertainty & ELBO Separation for Model",
            options=list(TWO_D_MODEL_NAMES),
            format_func=lambda k: label_map[k],
            index=0,
            key="ood_model_select",
        )
    with c_info:
        sel_stats = models_meta[selected_model]
        st.info(
            f"**{label_map[selected_model]}:** OOD ROC-AUC = **{sel_stats['ood_roc_auc']:.4f}** | "
            f"Mean ID −ELBO = **{sel_stats['id_neg_elbo_mean']:.1f}** nats vs. "
            f"Mean OOD −ELBO = **{sel_stats['ood_neg_elbo_mean']:.1f}** nats."
        )

    active_proj = proj_df[proj_df["model_name"] == selected_model]
    top_left, top_right = st.columns([1.0, 1.0], gap="medium")
    with top_left:
        st.plotly_chart(
            plot_uncertainty_map(
                active_proj,
                title=f"Posterior Uncertainty √(σ₁² + σ₂²) — {label_map[selected_model]}",
                height=440,
            ),
            theme=None,
            width="stretch",
        )
    with top_right:
        st.plotly_chart(plot_ood_roc_curves(models_meta, height=440), theme=None, width="stretch")

    id_scores = recons[f"id_neg_elbo_{selected_model}"]
    ood_scores = recons[f"ood_neg_elbo_{selected_model}"]
    ood_types = recons["ood_types"]

    mid_left, mid_right = st.columns([1.35, 1.0], gap="medium")
    with mid_left:
        st.plotly_chart(
            plot_ood_histogram(
                id_scores=id_scores,
                ood_scores=ood_scores,
                ood_types=ood_types,
                model_display_name=label_map[selected_model],
                height=400,
            ),
            theme=None,
            width="stretch",
        )
    with mid_right:
        st.markdown("##### Per-Category OOD Detection AUROC")
        cat_rows = []
        for name in ("ae_beta0", "vae_beta1", "vae_beta4", "vae_d16"):
            per_type = models_meta[name]["ood_per_type_auc"]
            cat_rows.append(
                {
                    "Model": models_meta[name]["display_name"],
                    "Overall": round(models_meta[name]["ood_roc_auc"], 4),
                    "Rotated 90°": round(per_type.get("rotated_90", 0.0), 4),
                    "Inverted": round(per_type.get("inverted_garment", 0.0), 4),
                    "Checkerboard": round(per_type.get("checkerboard", 0.0), 4),
                    "Noise": round(per_type.get("uniform_noise", 0.0), 4),
                }
            )
        st.dataframe(pd.DataFrame(cat_rows), width="stretch", hide_index=True)

    # Lowest-ELBO (most prototypical) vs Highest-ELBO (most anomalous) gallery
    gal_left, gal_right = st.columns([1.0, 1.0], gap="medium")
    with gal_left:
        proto_labels = [
            FASHION_MNIST_CLASSES[int(c)].split("/")[0] for c in recons["prototypical_labels"]
        ]
        st.plotly_chart(
            plot_elbo_gallery(
                images=recons["prototypical_images"],
                labels_or_sources=proto_labels,
                scores=recons["prototypical_scores"],
                title="Lowest −ELBO (Most Prototypical Fashion-MNIST Samples, β=1.0)",
                height=210,
            ),
            theme=None,
            width="stretch",
        )
    with gal_right:
        anom_sources = [
            str(s).replace("OOD: ", "").split("/")[0] for s in recons["anomalous_sources"]
        ]
        st.plotly_chart(
            plot_elbo_gallery(
                images=recons["anomalous_images"],
                labels_or_sources=anom_sources,
                scores=recons["anomalous_scores"],
                title="Highest −ELBO (Most Anomalous / OOD Samples, β=1.0)",
                height=210,
            ),
            theme=None,
            width="stretch",
        )


def main() -> None:
    """Entrypoint for the Streamlit 2D Latent Fashion VAE Lab dashboard."""
    if not (ARTIFACTS_DIR / "decoders_fp16.npz").exists():
        st.error(
            "Pre-trained artifacts were not found in `artifacts/`. "
            "Run `python scripts/run_pipeline.py` first."
        )
        st.stop()

    decoders = _load_decoders()
    summary = _load_summary()
    centroids = _load_centroids()
    history_df = _load_history()
    proj_df = _load_projections()
    recons = _load_recons()

    _init_session_state(centroids)
    _render_header()

    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "1. Manifold & Latent Atlas (144 Garments)",
            "2. Dream Lab: Live Synthesis, Morph & Arithmetic",
            "3. Rate-Distortion & β-VAE Trade-Offs",
            "4. Uncertainty & ELBO Anomaly Detection",
        ]
    )

    with tab1:
        _render_tab_manifold(decoders, summary, centroids, proj_df)
    with tab2:
        _render_tab_dream_lab(decoders, summary, centroids, proj_df, recons)
    with tab3:
        _render_tab_rate_distortion(summary, history_df, recons)
    with tab4:
        _render_tab_ood(summary, proj_df, recons)


if __name__ == "__main__":
    main()
