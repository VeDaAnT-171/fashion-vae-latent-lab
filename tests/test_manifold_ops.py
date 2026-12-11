"""Unit tests for manifold grid synthesis, LERP/SLERP morphing, and latent arithmetic."""

from __future__ import annotations

import numpy as np
import torch

from vae_lab.analytics.latent_ops import (
    compute_class_centroids,
    decode_arithmetic,
    find_nearest_samples,
    latent_arithmetic,
    linear_interpolate,
    morph_latent_path,
    spherical_interpolate,
)
from vae_lab.analytics.manifold import build_latent_grid, synthesize_manifold_mosaic
from vae_lab.models.numpy_decoder import NumpyDecoder
from vae_lab.models.vae import FashionVAE


def _make_dummy_decoder(seed: int = 42) -> NumpyDecoder:
    torch.manual_seed(seed)
    model = FashionVAE(latent_dim=2)
    return NumpyDecoder.from_weights_dict(model.export_decoder_weights(dtype=np.float32))


def test_manifold_grid_modes_and_mosaic_shape() -> None:
    """12x12 manifold mosaic yields exact (336, 336) shape with pixels bounded in [0, 1]."""
    decoder = _make_dummy_decoder()

    for mode in ("quantile", "uniform"):
        grid = synthesize_manifold_mosaic(decoder, grid_size=12, mode=mode)
        assert grid.z_coords.shape == (144, 2)
        assert grid.mosaic.shape == (336, 336)
        assert np.all(np.isfinite(grid.mosaic))
        assert np.all((grid.mosaic >= 0.0) & (grid.mosaic <= 1.0))
        assert np.all(np.diff(grid.z1_axis) > 0.0)
        assert np.all(np.diff(grid.z2_axis) < 0.0)

    z_unif, _, _ = build_latent_grid(grid_size=12, mode="uniform", uniform_bounds=(-3.0, 3.0))
    assert np.isclose(z_unif.min(), -3.0)
    assert np.isclose(z_unif.max(), 3.0)


def test_lerp_and_slerp_endpoints_and_edge_cases() -> None:
    """LERP and SLERP match exact endpoints and remain finite for edge geometries."""
    pairs = [
        (np.array([-1.5, 0.8]), np.array([1.2, -0.6])),
        (np.array([0.0, 0.0]), np.array([1.0, 1.0])),
        (np.array([2.0, 0.0]), np.array([-2.0, 0.0])),
        (np.array([0.5, 0.5]), np.array([0.5, 0.5])),
    ]
    for z_a, z_b in pairs:
        lerp_path = linear_interpolate(z_a, z_b, steps=8)
        slerp_path = spherical_interpolate(z_a, z_b, steps=8)
        assert lerp_path.shape == (8, 2)
        assert slerp_path.shape == (8, 2)
        assert np.all(np.isfinite(lerp_path)) and np.all(np.isfinite(slerp_path))
        assert np.allclose(lerp_path[0], z_a, atol=1e-6)
        assert np.allclose(lerp_path[-1], z_b, atol=1e-6)
        assert np.allclose(slerp_path[0], z_a, atol=1e-6)
        assert np.allclose(slerp_path[-1], z_b, atol=1e-6)


def test_morph_and_latent_arithmetic() -> None:
    """Vector arithmetic and live morph decoding produce valid coordinates and images."""
    decoder = _make_dummy_decoder()
    rng = np.random.default_rng(42)
    z_bank = rng.normal(size=(100, 2)).astype(np.float32)
    labels = np.repeat(np.arange(10), 10)
    centroids = compute_class_centroids(z_bank, labels)

    assert len(centroids) == 10
    arith = latent_arithmetic(centroids, "Ankle boot", "Sandal", "Sneaker")
    expected = arith["z_a"] - arith["z_b"] + arith["z_c"]
    assert np.allclose(arith["z_result"], expected, atol=1e-6)

    decoded_arith = decode_arithmetic(decoder, centroids, "Ankle boot", "Sandal", "Sneaker")
    for key in ("img_a", "img_b", "img_c", "img_result"):
        assert decoded_arith[key].shape == (28, 28)
        assert np.all((decoded_arith[key] >= 0.0) & (decoded_arith[key] <= 1.0))

    path, frames = morph_latent_path(
        decoder,
        z_start=arith["z_a"],
        z_end=arith["z_c"],
        steps=8,
        mode="slerp",
    )
    assert path.shape == (8, 2)
    assert frames.shape == (8, 28, 28)

    neighbours = find_nearest_samples(arith["z_result"], z_bank, labels, top_k=5)
    assert len(neighbours) == 5
    dists = [n["distance"] for n in neighbours]
    assert dists == sorted(dists)
