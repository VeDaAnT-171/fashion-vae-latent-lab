"""Latent manifold generation, vector arithmetic, and probabilistic diagnostics."""

from vae_lab.analytics.latent_ops import (
    compute_class_centroids,
    decode_arithmetic,
    find_nearest_samples,
    latent_arithmetic,
    linear_interpolate,
    morph_latent_path,
    spherical_interpolate,
)
from vae_lab.analytics.manifold import (
    ManifoldGrid,
    build_latent_grid,
    stitch_image_grid,
    synthesize_manifold_mosaic,
)

__all__ = [
    "ManifoldGrid",
    "build_latent_grid",
    "compute_class_centroids",
    "decode_arithmetic",
    "find_nearest_samples",
    "latent_arithmetic",
    "linear_interpolate",
    "morph_latent_path",
    "spherical_interpolate",
    "stitch_image_grid",
    "synthesize_manifold_mosaic",
]
