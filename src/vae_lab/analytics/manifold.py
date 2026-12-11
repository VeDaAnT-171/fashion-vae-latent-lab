"""2D latent manifold grids (Uniform & Inverse-CDF Gaussian Quantile) and mosaic stitching."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from scipy.stats import norm

from vae_lab.config import (
    MANIFOLD_GRID_SIZE,
    MANIFOLD_QUANTILE_BOUNDS,
    MANIFOLD_UNIFORM_BOUNDS,
)
from vae_lab.models.numpy_decoder import NumpyDecoder


@dataclass(frozen=True)
class ManifoldGrid:
    """Synthesised 2D latent manifold mosaic and coordinate axes.

    Attributes
    ----------
    mosaic : np.ndarray
        Stitched 2D grayscale image of shape ``(grid_size * 28, grid_size * 28)`` in ``[0, 1]``.
    z_coords : np.ndarray
        Evaluated 2D coordinates of shape ``(grid_size**2, 2)``.
    z1_axis : np.ndarray
        Ascending horizontal coordinate ticks of shape ``(grid_size,)``.
    z2_axis : np.ndarray
        Descending vertical coordinate ticks (top-to-bottom) of shape ``(grid_size,)``.
    mode : str
        Grid sampling mode (``'quantile'`` or ``'uniform'``).
    grid_size : int
        Number of cells per axis.
    """

    mosaic: np.ndarray
    z_coords: np.ndarray
    z1_axis: np.ndarray
    z2_axis: np.ndarray
    mode: str
    grid_size: int


def build_latent_grid(
    grid_size: int = MANIFOLD_GRID_SIZE,
    mode: Literal["quantile", "uniform"] = "quantile",
    uniform_bounds: tuple[float, float] = MANIFOLD_UNIFORM_BOUNDS,
    quantile_bounds: tuple[float, float] = MANIFOLD_QUANTILE_BOUNDS,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Construct a 2D latent evaluation grid in Cartesian row-major (top-to-bottom) order.

    Parameters
    ----------
    grid_size : int, default=12
        Number of grid points along each latent axis (``12 -> 144`` points).
    mode : {'quantile', 'uniform'}, default='quantile'
        ``'quantile'`` spaces points via inverse-CDF of ``N(0, 1)`` so every cell has equal
        prior probability mass. ``'uniform'`` spaces points linearly over ``uniform_bounds``.
    uniform_bounds : tuple[float, float], default=(-3.0, 3.0)
        Min/max coordinates for uniform grid mode.
    quantile_bounds : tuple[float, float], default=(0.05, 0.95)
        Cumulative probability bounds for inverse-CDF Gaussian quantile grid mode.

    Returns
    -------
    tuple[np.ndarray, np.ndarray, np.ndarray]
        ``(z_coords, z1_axis, z2_axis)`` where ``z_coords`` has shape ``(grid_size**2, 2)``,
        ``z1_axis`` ascends left-to-right, and ``z2_axis`` descends top-to-bottom.
    """
    if grid_size < 2:
        raise ValueError("grid_size must be at least 2.")

    if mode == "quantile":
        q_low, q_high = quantile_bounds
        if not (0.0 < q_low < q_high < 1.0):
            raise ValueError("quantile_bounds must satisfy 0 < q_low < q_high < 1.")
        probs = np.linspace(q_low, q_high, grid_size, dtype=np.float64)
        axis_asc = norm.ppf(probs).astype(np.float32)
    elif mode == "uniform":
        z_min, z_max = uniform_bounds
        if z_min >= z_max:
            raise ValueError("uniform_bounds must satisfy z_min < z_max.")
        axis_asc = np.linspace(z_min, z_max, grid_size, dtype=np.float32)
    else:
        raise ValueError(f"Unsupported grid mode {mode!r}; expected 'quantile' or 'uniform'.")

    z1_axis = axis_asc
    # Top row of the image corresponds to +z2 so image Y matches standard Cartesian orientation.
    z2_axis = axis_asc[::-1].copy()

    grid_z1, grid_z2 = np.meshgrid(z1_axis, z2_axis)
    z_coords = np.column_stack([grid_z1.ravel(), grid_z2.ravel()]).astype(np.float32)
    return z_coords, z1_axis, z2_axis


def stitch_image_grid(images: np.ndarray, grid_size: int) -> np.ndarray:
    """Stitch a batch of ``(grid_size**2, H, W)`` images into a single 2D mosaic array.

    Parameters
    ----------
    images : np.ndarray
        Batch of grayscale images with shape ``(grid_size * grid_size, H, W)``.
    grid_size : int
        Number of rows and columns in the square mosaic.

    Returns
    -------
    np.ndarray
        Single 2D mosaic image of shape ``(grid_size * H, grid_size * W)``.
    """
    arr = np.asarray(images, dtype=np.float32)
    if arr.ndim != 3 or arr.shape[0] != grid_size * grid_size:
        raise ValueError(
            f"Expected images of shape ({grid_size * grid_size}, H, W), got {arr.shape}."
        )
    _, height, width = arr.shape
    mosaic = (
        arr.reshape(grid_size, grid_size, height, width)
        .transpose(0, 2, 1, 3)
        .reshape(grid_size * height, grid_size * width)
    )
    return np.clip(mosaic, 0.0, 1.0)


def synthesize_manifold_mosaic(
    decoder: NumpyDecoder,
    grid_size: int = MANIFOLD_GRID_SIZE,
    mode: Literal["quantile", "uniform"] = "quantile",
    uniform_bounds: tuple[float, float] = MANIFOLD_UNIFORM_BOUNDS,
    quantile_bounds: tuple[float, float] = MANIFOLD_QUANTILE_BOUNDS,
) -> ManifoldGrid:
    """Decode an ``NxN`` grid of unseen 2D latent coordinates live via NumPy.

    Parameters
    ----------
    decoder : NumpyDecoder
        Pure-NumPy decoder with ``latent_dim == 2``.
    grid_size : int, default=12
        Grid resolution along each axis (default 12x12 = 144 garments).
    mode : {'quantile', 'uniform'}, default='quantile'
        Latent coordinate spacing rule.
    uniform_bounds : tuple[float, float], default=(-3.0, 3.0)
        Bounds used when ``mode='uniform'``.
    quantile_bounds : tuple[float, float], default=(0.05, 0.95)
        Probability bounds used when ``mode='quantile'``.

    Returns
    -------
    ManifoldGrid
        Complete manifold mosaic and coordinate metadata.
    """
    if decoder.latent_dim != 2:
        raise ValueError(f"Manifold mosaic requires a 2D decoder, got {decoder.latent_dim}D.")

    z_coords, z1_axis, z2_axis = build_latent_grid(
        grid_size=grid_size,
        mode=mode,
        uniform_bounds=uniform_bounds,
        quantile_bounds=quantile_bounds,
    )
    decoded = decoder.decode(z_coords)
    mosaic = stitch_image_grid(decoded, grid_size=grid_size)
    return ManifoldGrid(
        mosaic=mosaic,
        z_coords=z_coords,
        z1_axis=z1_axis,
        z2_axis=z2_axis,
        mode=mode,
        grid_size=grid_size,
    )
