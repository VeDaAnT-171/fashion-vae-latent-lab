"""Dark-theme Plotly visualisations for latent manifolds, RD curves, and OOD diagnostics."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from vae_lab.config import CLASS_COLOR_PALETTE, FASHION_MNIST_CLASSES

_DARK_BG = "#0B1120"
_DARK_PANEL = "#111827"
_GRID_COLOR = "rgba(148, 163, 184, 0.14)"
_TEXT_COLOR = "#E2E8F0"
_MUTED_TEXT = "#94A3B8"

_MODEL_COLORS: dict[str, str] = {
    "ae_beta0": "#F97316",
    "vae_beta1": "#38BDF8",
    "vae_beta4": "#A78BFA",
    "vae_d16": "#34D399",
}


def _apply_dark_layout(
    fig: go.Figure,
    title: str,
    height: int = 500,
    margin: dict[str, int] | None = None,
) -> go.Figure:
    """Apply consistent high-contrast dark theme styling to a Plotly figure."""
    fig.update_layout(
        title=dict(text=title, font=dict(size=15, color=_TEXT_COLOR), x=0.01),
        paper_bgcolor=_DARK_BG,
        plot_bgcolor=_DARK_PANEL,
        font=dict(color=_TEXT_COLOR, family="Inter, system-ui, sans-serif", size=12),
        height=height,
        margin=margin or dict(l=46, r=20, t=46, b=42),
    )
    return fig


def plot_manifold_mosaic(
    mosaic: np.ndarray,
    z1_axis: np.ndarray,
    z2_axis: np.ndarray,
    mode: str,
    title: str = "12×12 Synthesised Fashion Manifold (144 Unseen Garments)",
    height: int = 560,
) -> go.Figure:
    """Render the stitched NxN latent manifold mosaic with coordinate ticks."""
    grid_n = len(z1_axis)
    cell_px = mosaic.shape[0] // grid_n
    tick_centers = np.arange(grid_n) * cell_px + cell_px / 2.0 - 0.5
    step = 2 if grid_n >= 10 else 1

    fig = go.Figure(
        data=go.Heatmap(
            z=mosaic,
            colorscale="Gray",
            zmin=0.0,
            zmax=1.0,
            showscale=False,
            hovertemplate="pixel (%{x}, %{y})<br>intensity=%{z:.3f}<extra></extra>",
        )
    )
    fig.update_xaxes(
        tickmode="array",
        tickvals=tick_centers[::step],
        ticktext=[f"{v:+.2f}" for v in z1_axis[::step]],
        title_text=f"z₁ ({mode} grid)",
        showgrid=False,
        zeroline=False,
    )
    fig.update_yaxes(
        autorange="reversed",
        scaleanchor="x",
        scaleratio=1,
        tickmode="array",
        tickvals=tick_centers[::step],
        ticktext=[f"{v:+.2f}" for v in z2_axis[::step]],
        title_text="z₂",
        showgrid=False,
        zeroline=False,
    )
    return _apply_dark_layout(fig, title=title, height=height, margin=dict(l=52, r=18, t=46, b=46))


def plot_latent_atlas(
    proj_df: pd.DataFrame,
    centroids: dict[str, dict[str, Any]] | None = None,
    highlight_point: tuple[float, float] | None = None,
    trajectory: np.ndarray | None = None,
    trajectory_label: str = "Morph Path",
    show_prior_rings: bool = True,
    title: str = "2D Latent Space Atlas with N(0, I) Prior Rings",
    height: int = 560,
) -> go.Figure:
    """Plot 2D latent projections coloured by class with prior rings, centroids, and paths."""
    fig = go.Figure()

    for cls_idx, cls_name in enumerate(FASHION_MNIST_CLASSES):
        sub = proj_df[proj_df["label"] == cls_idx]
        if sub.empty:
            continue
        fig.add_trace(
            go.Scattergl(
                x=sub["z1"],
                y=sub["z2"],
                mode="markers",
                name=cls_name,
                marker=dict(
                    size=4.5,
                    opacity=0.68,
                    color=CLASS_COLOR_PALETTE[cls_idx % len(CLASS_COLOR_PALETTE)],
                ),
                customdata=np.column_stack([sub["bce"], sub["kl"]]),
                hovertemplate=(
                    f"<b>{cls_name}</b><br>"
                    "z₁=%{x:.3f}, z₂=%{y:.3f}<br>"
                    "BCE=%{customdata[0]:.1f}, KL=%{customdata[1]:.2f}<extra></extra>"
                ),
            )
        )

    if show_prior_rings:
        theta = np.linspace(0.0, 2.0 * np.pi, 180)
        for radius, dash, label in (
            (1.0, "dot", "1σ prior"),
            (2.0, "dash", "2σ prior"),
            (3.0, "dashdot", "3σ prior"),
        ):
            fig.add_trace(
                go.Scatter(
                    x=radius * np.cos(theta),
                    y=radius * np.sin(theta),
                    mode="lines",
                    name=label,
                    line=dict(color="rgba(248, 250, 252, 0.36)", width=1.2, dash=dash),
                    hoverinfo="skip",
                    showlegend=(radius == 2.0),
                )
            )

    if centroids:
        cx = [float(centroids[c]["mean"][0]) for c in FASHION_MNIST_CLASSES if c in centroids]
        cy = [float(centroids[c]["mean"][1]) for c in FASHION_MNIST_CLASSES if c in centroids]
        names = [c for c in FASHION_MNIST_CLASSES if c in centroids]
        fig.add_trace(
            go.Scatter(
                x=cx,
                y=cy,
                mode="markers+text",
                name="Class Centroids",
                text=[n.split("/")[0] for n in names],
                textposition="top center",
                textfont=dict(size=10, color="#F8FAFC"),
                marker=dict(
                    size=9,
                    symbol="diamond",
                    color="#F8FAFC",
                    line=dict(color="#0F172A", width=1.2),
                ),
                hovertemplate="<b>%{text}</b><br>z₁=%{x:.3f}, z₂=%{y:.3f}<extra></extra>",
            )
        )

    if trajectory is not None and len(trajectory) >= 2:
        fig.add_trace(
            go.Scatter(
                x=trajectory[:, 0],
                y=trajectory[:, 1],
                mode="lines+markers",
                name=trajectory_label,
                line=dict(color="#FACC15", width=2.8),
                marker=dict(size=7, color="#FDE047", line=dict(color="#0F172A", width=1)),
            )
        )

    if highlight_point is not None:
        fig.add_trace(
            go.Scatter(
                x=[highlight_point[0]],
                y=[highlight_point[1]],
                mode="markers",
                name="Active Query (z₁, z₂)",
                marker=dict(
                    size=16,
                    symbol="cross-thin",
                    color="#F43F5E",
                    line=dict(color="#F43F5E", width=3),
                ),
            )
        )

    fig.update_xaxes(title_text="z₁", gridcolor=_GRID_COLOR, zerolinecolor=_GRID_COLOR)
    fig.update_yaxes(
        title_text="z₂",
        gridcolor=_GRID_COLOR,
        zerolinecolor=_GRID_COLOR,
        scaleanchor="x",
        scaleratio=1,
    )
    fig.update_layout(
        legend=dict(
            bgcolor="rgba(15, 23, 42, 0.72)",
            bordercolor=_GRID_COLOR,
            borderwidth=1,
            font=dict(size=10),
        )
    )
    return _apply_dark_layout(fig, title=title, height=height)


def plot_single_garment(
    image: np.ndarray,
    title: str = "Live Synthesised Garment",
    height: int = 320,
) -> go.Figure:
    """Render a single 28x28 grayscale garment cleanly on a dark canvas."""
    fig = go.Figure(
        data=go.Heatmap(
            z=image,
            colorscale="Gray",
            zmin=0.0,
            zmax=1.0,
            showscale=False,
            hovertemplate="(%{x}, %{y}) = %{z:.3f}<extra></extra>",
        )
    )
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False, autorange="reversed", scaleanchor="x", scaleratio=1)
    return _apply_dark_layout(fig, title=title, height=height, margin=dict(l=12, r=12, t=42, b=12))


def plot_morph_strip(
    frames: np.ndarray,
    path: np.ndarray,
    start_label: str,
    end_label: str,
    mode: str,
    height: int = 230,
) -> go.Figure:
    """Render a multi-frame horizontal interpolation strip with coordinate subtitles."""
    n_steps = len(frames)
    subtitles = [f"({pt[0]:+.2f}, {pt[1]:+.2f})" for pt in path]
    fig = make_subplots(rows=1, cols=n_steps, subplot_titles=subtitles, horizontal_spacing=0.02)

    for idx in range(n_steps):
        fig.add_trace(
            go.Heatmap(
                z=frames[idx],
                colorscale="Gray",
                zmin=0.0,
                zmax=1.0,
                showscale=False,
                hoverinfo="skip",
            ),
            row=1,
            col=idx + 1,
        )
        fig.update_xaxes(visible=False, row=1, col=idx + 1)
        fig.update_yaxes(
            visible=False,
            autorange="reversed",
            scaleanchor=f"x{idx + 1 if idx > 0 else ''}",
            scaleratio=1,
            row=1,
            col=idx + 1,
        )

    fig.update_annotations(font=dict(size=10, color=_MUTED_TEXT))
    return _apply_dark_layout(
        fig,
        title=f"{mode.upper()} Morph Trajectory: {start_label} → {end_label}",
        height=height,
        margin=dict(l=12, r=12, t=58, b=14),
    )


def plot_arithmetic_panel(
    arith_result: dict[str, np.ndarray],
    class_a: str,
    class_b: str,
    class_c: str,
    height: int = 240,
) -> go.Figure:
    """Render the 4-panel latent vector arithmetic benchmark: A - B + C = Result."""
    panels = [
        (f"(+) {class_a}", arith_result["img_a"], arith_result["z_a"]),
        (f"(−) {class_b}", arith_result["img_b"], arith_result["z_b"]),
        (f"(+) {class_c}", arith_result["img_c"], arith_result["z_c"]),
        ("(=) Synthesised", arith_result["img_result"], arith_result["z_result"]),
    ]
    subtitles = [f"{lbl}<br>({z[0]:+.2f}, {z[1]:+.2f})" for lbl, _, z in panels]
    fig = make_subplots(rows=1, cols=4, subplot_titles=subtitles, horizontal_spacing=0.04)

    for idx, (_, img, _) in enumerate(panels):
        fig.add_trace(
            go.Heatmap(
                z=img,
                colorscale="Gray",
                zmin=0.0,
                zmax=1.0,
                showscale=False,
                hoverinfo="skip",
            ),
            row=1,
            col=idx + 1,
        )
        fig.update_xaxes(visible=False, row=1, col=idx + 1)
        fig.update_yaxes(
            visible=False,
            autorange="reversed",
            scaleanchor=f"x{idx + 1 if idx > 0 else ''}",
            scaleratio=1,
            row=1,
            col=idx + 1,
        )

    fig.update_annotations(font=dict(size=11, color=_TEXT_COLOR))
    return _apply_dark_layout(
        fig,
        title=f"Latent Vector Arithmetic: {class_a} − {class_b} + {class_c}",
        height=height,
        margin=dict(l=16, r=16, t=68, b=16),
    )


def plot_training_dynamics(history_df: pd.DataFrame, height: int = 380) -> go.Figure:
    """Plot synchronised Test BCE (Distortion) and Test KL (Rate) across training epochs."""
    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=("Test Reconstruction Loss (BCE, nats)", "Test KL Divergence (Rate, nats)"),
        horizontal_spacing=0.09,
    )

    for model_name, group in history_df.groupby("model_name", sort=False):
        color = _MODEL_COLORS.get(str(model_name), "#E2E8F0")
        display = str(group["display_name"].iloc[0])
        fig.add_trace(
            go.Scatter(
                x=group["epoch"],
                y=group["test_bce"],
                mode="lines+markers",
                name=display,
                legendgroup=str(model_name),
                line=dict(color=color, width=2.4),
                marker=dict(size=5),
            ),
            row=1,
            col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=group["epoch"],
                y=group["test_kl"],
                mode="lines+markers",
                name=display,
                legendgroup=str(model_name),
                showlegend=False,
                line=dict(color=color, width=2.4),
                marker=dict(size=5),
            ),
            row=1,
            col=2,
        )

    fig.update_xaxes(title_text="Epoch", gridcolor=_GRID_COLOR, dtick=3)
    fig.update_yaxes(title_text="BCE (nats)", gridcolor=_GRID_COLOR, row=1, col=1)
    fig.update_yaxes(title_text="KL Divergence (nats)", gridcolor=_GRID_COLOR, row=1, col=2)
    fig.update_layout(
        legend=dict(orientation="h", yanchor="bottom", y=-0.26, xanchor="center", x=0.5)
    )
    return _apply_dark_layout(
        fig,
        title="Training Dynamics Across β-Regimes & Bottleneck Capacities",
        height=height,
        margin=dict(l=52, r=20, t=58, b=72),
    )


def plot_rate_distortion_frontier(
    models_summary: dict[str, dict[str, Any]],
    height: int = 380,
) -> go.Figure:
    """Plot the Rate-Distortion frontier (Test KL vs Test BCE) across all 4 models."""
    fig = go.Figure()

    ordered_2d = [m for m in ("ae_beta0", "vae_beta1", "vae_beta4") if m in models_summary]
    if ordered_2d:
        fig.add_trace(
            go.Scatter(
                x=[models_summary[m]["test_kl"] for m in ordered_2d],
                y=[models_summary[m]["test_bce"] for m in ordered_2d],
                mode="lines",
                name="2D β-Frontier",
                line=dict(color="rgba(148, 163, 184, 0.5)", width=2, dash="dash"),
                hoverinfo="skip",
            )
        )

    for model_name, stats in models_summary.items():
        fig.add_trace(
            go.Scatter(
                x=[stats["test_kl"]],
                y=[stats["test_bce"]],
                mode="markers+text",
                name=stats["display_name"],
                text=[f"{stats['display_name']}<br>PSNR {stats['psnr_db']:.1f} dB"],
                textposition="top center",
                textfont=dict(size=10),
                marker=dict(
                    size=14 if stats["latent_dim"] == 2 else 17,
                    symbol="circle" if stats["latent_dim"] == 2 else "star",
                    color=_MODEL_COLORS.get(model_name, "#E2E8F0"),
                    line=dict(color="#F8FAFC", width=1.2),
                ),
                hovertemplate=(
                    f"<b>{stats['display_name']}</b><br>"
                    "Rate (KL)=%{x:.2f} nats<br>"
                    "Distortion (BCE)=%{y:.2f} nats<br>"
                    f"SSIM={stats['ssim']:.3f}, 5-NN={stats['knn_purity_5']:.3f}<extra></extra>"
                ),
            )
        )

    fig.update_xaxes(title_text="Rate: Mean KL Divergence (nats)", gridcolor=_GRID_COLOR)
    fig.update_yaxes(title_text="Distortion: Mean Test BCE (nats)", gridcolor=_GRID_COLOR)
    fig.update_layout(showlegend=False)
    return _apply_dark_layout(
        fig,
        title="Rate-Distortion Trade-Off Plane (2D β-Sweep vs 16D Capacity)",
        height=height,
        margin=dict(l=54, r=28, t=50, b=46),
    )


def plot_reconstruction_comparison(
    originals: np.ndarray,
    recons_by_model: dict[str, np.ndarray],
    labels: np.ndarray,
    row_indices: tuple[int, ...] = (0, 1, 3, 5, 7, 9),
    height: int = 440,
) -> go.Figure:
    """Plot side-by-side Original vs Reconstructed samples across all 4 models."""
    col_specs = [
        ("Original", originals),
        ("2D AE (β=0)", recons_by_model["ae_beta0"]),
        ("2D VAE (β=1)", recons_by_model["vae_beta1"]),
        ("2D β-VAE (β=4)", recons_by_model["vae_beta4"]),
        ("16D VAE (β=1)", recons_by_model["vae_d16"]),
    ]

    # Render a grid of (n_rows, 5) image comparisons across all models
    n_rows = len(row_indices)
    n_cols = len(col_specs)
    fig = make_subplots(
        rows=n_rows,
        cols=n_cols,
        column_titles=[title for title, _ in col_specs],
        row_titles=[FASHION_MNIST_CLASSES[int(labels[i])] for i in row_indices],
        horizontal_spacing=0.015,
        vertical_spacing=0.025,
    )

    for r_pos, sample_idx in enumerate(row_indices, start=1):
        for c_pos, (_, img_bank) in enumerate(col_specs, start=1):
            fig.add_trace(
                go.Heatmap(
                    z=img_bank[sample_idx],
                    colorscale="Gray",
                    zmin=0.0,
                    zmax=1.0,
                    showscale=False,
                    hoverinfo="skip",
                ),
                row=r_pos,
                col=c_pos,
            )
            fig.update_xaxes(visible=False, row=r_pos, col=c_pos)
            fig.update_yaxes(visible=False, autorange="reversed", row=r_pos, col=c_pos)

    fig.update_annotations(font=dict(size=10, color=_TEXT_COLOR))
    return _apply_dark_layout(
        fig,
        title="Original vs. Reconstructed Test Garments (2D Compression vs. 16D Bottleneck)",
        height=height,
        margin=dict(l=24, r=90, t=58, b=16),
    )


def plot_uncertainty_map(
    proj_df: pd.DataFrame,
    title: str = "Encoder Posterior Uncertainty Map √(σ₁² + σ₂²)",
    height: int = 470,
) -> go.Figure:
    """Plot 2D latent scatter coloured by total posterior standard deviation."""
    fig = go.Figure(
        data=go.Scattergl(
            x=proj_df["z1"],
            y=proj_df["z2"],
            mode="markers",
            marker=dict(
                size=5,
                color=proj_df["sigma_norm"],
                colorscale="Plasma",
                showscale=True,
                colorbar=dict(title="√(σ₁²+σ₂²)", len=0.85),
                opacity=0.82,
            ),
            text=proj_df["class_name"],
            customdata=np.column_stack([proj_df["logv1"], proj_df["logv2"], proj_df["kl"]]),
            hovertemplate=(
                "<b>%{text}</b><br>"
                "z₁=%{x:.3f}, z₂=%{y:.3f}<br>"
                "σ_norm=%{marker.color:.3f}<br>"
                "logσ²=(%{customdata[0]:.2f}, %{customdata[1]:.2f}), KL=%{customdata[2]:.2f}"
                "<extra></extra>"
            ),
        )
    )
    theta = np.linspace(0.0, 2.0 * np.pi, 160)
    for radius in (1.0, 2.0):
        fig.add_trace(
            go.Scatter(
                x=radius * np.cos(theta),
                y=radius * np.sin(theta),
                mode="lines",
                line=dict(color="rgba(248, 250, 252, 0.35)", width=1.1, dash="dot"),
                showlegend=False,
                hoverinfo="skip",
            )
        )
    fig.update_xaxes(title_text="z₁", gridcolor=_GRID_COLOR, zerolinecolor=_GRID_COLOR)
    fig.update_yaxes(
        title_text="z₂",
        gridcolor=_GRID_COLOR,
        zerolinecolor=_GRID_COLOR,
        scaleanchor="x",
        scaleratio=1,
    )
    return _apply_dark_layout(fig, title=title, height=height)


def plot_ood_histogram(
    id_scores: np.ndarray,
    ood_scores: np.ndarray,
    ood_types: np.ndarray,
    model_display_name: str,
    height: int = 430,
) -> go.Figure:
    """Plot overlapping Negative ELBO distributions for clean ID vs OOD categories."""
    fig = go.Figure()
    upper_clip = float(np.percentile(np.concatenate([id_scores, ood_scores]), 99.0))
    id_clipped = np.clip(id_scores, 0.0, upper_clip)

    fig.add_trace(
        go.Histogram(
            x=id_clipped,
            histnorm="probability density",
            nbinsx=45,
            name="Fashion-MNIST (ID)",
            opacity=0.65,
            marker_color="#38BDF8",
        )
    )

    ood_palette = {
        "rotated_90": "#FBBF24",
        "inverted_garment": "#F472B6",
        "checkerboard": "#A78BFA",
        "uniform_noise": "#FB7185",
    }
    for cat, color in ood_palette.items():
        mask = ood_types == cat
        if not np.any(mask):
            continue
        fig.add_trace(
            go.Histogram(
                x=np.clip(ood_scores[mask], 0.0, upper_clip),
                histnorm="probability density",
                nbinsx=35,
                name=f"OOD: {cat}",
                opacity=0.52,
                marker_color=color,
            )
        )

    fig.update_layout(barmode="overlay")
    fig.update_xaxes(title_text="Negative ELBO Score (BCE + KL, nats)", gridcolor=_GRID_COLOR)
    fig.update_yaxes(title_text="Density", gridcolor=_GRID_COLOR)
    fig.update_layout(
        legend=dict(orientation="h", yanchor="bottom", y=-0.28, xanchor="center", x=0.5)
    )
    return _apply_dark_layout(
        fig,
        title=f"Unsupervised Negative-ELBO Surprise Separation ({model_display_name})",
        height=height,
        margin=dict(l=52, r=18, t=48, b=78),
    )


def plot_ood_roc_curves(
    models_summary: dict[str, dict[str, Any]],
    height: int = 430,
) -> go.Figure:
    """Plot OOD detection ROC curves with AUROC scores across all benchmark models."""
    fig = go.Figure()
    for model_name, stats in models_summary.items():
        fig.add_trace(
            go.Scatter(
                x=stats["ood_roc_fpr"],
                y=stats["ood_roc_tpr"],
                mode="lines",
                name=f"{stats['display_name']} (AUC={stats['ood_roc_auc']:.3f})",
                line=dict(color=_MODEL_COLORS.get(model_name, "#E2E8F0"), width=2.6),
            )
        )

    fig.add_trace(
        go.Scatter(
            x=[0.0, 1.0],
            y=[0.0, 1.0],
            mode="lines",
            name="Random Baseline (AUC=0.500)",
            line=dict(color="rgba(148, 163, 184, 0.45)", width=1.3, dash="dash"),
        )
    )

    fig.update_xaxes(title_text="False Positive Rate", gridcolor=_GRID_COLOR, range=[0.0, 1.0])
    fig.update_yaxes(title_text="True Positive Rate", gridcolor=_GRID_COLOR, range=[0.0, 1.02])
    fig.update_layout(
        legend=dict(
            bgcolor="rgba(15, 23, 42, 0.72)",
            bordercolor=_GRID_COLOR,
            borderwidth=1,
            x=0.38,
            y=0.06,
            font=dict(size=10.5),
        )
    )
    return _apply_dark_layout(
        fig,
        title="OOD Anomaly Detection ROC Curves (Negative ELBO Score)",
        height=height,
    )


def plot_elbo_gallery(
    images: np.ndarray,
    labels_or_sources: list[str],
    scores: np.ndarray,
    title: str,
    height: int = 210,
) -> go.Figure:
    """Render an 8-column gallery of lowest-ELBO or highest-ELBO images."""
    n_cols = len(images)
    subtitles = [
        f"{src}<br>-ELBO={sc:.0f}" for src, sc in zip(labels_or_sources, scores, strict=True)
    ]
    fig = make_subplots(rows=1, cols=n_cols, subplot_titles=subtitles, horizontal_spacing=0.02)

    for idx in range(n_cols):
        fig.add_trace(
            go.Heatmap(
                z=images[idx],
                colorscale="Gray",
                zmin=0.0,
                zmax=1.0,
                showscale=False,
                hoverinfo="skip",
            ),
            row=1,
            col=idx + 1,
        )
        fig.update_xaxes(visible=False, row=1, col=idx + 1)
        fig.update_yaxes(
            visible=False,
            autorange="reversed",
            scaleanchor=f"x{idx + 1 if idx > 0 else ''}",
            scaleratio=1,
            row=1,
            col=idx + 1,
        )

    fig.update_annotations(font=dict(size=9.5, color=_TEXT_COLOR))
    return _apply_dark_layout(
        fig,
        title=title,
        height=height,
        margin=dict(l=12, r=12, t=62, b=10),
    )
