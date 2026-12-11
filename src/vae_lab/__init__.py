"""Fashion VAE Latent Lab: Probabilistic Generation, Rate-Distortion & Manifold Diagnostics."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from vae_lab.config import (
    ARTIFACTS_DIR,
    CANONICAL_PARAM_COUNT,
    FASHION_MNIST_CLASSES,
    MODEL_SPECS,
    MODEL_SPECS_BY_NAME,
    ModelSpec,
)
from vae_lab.models.numpy_decoder import NumpyDecoder, load_decoder_bundle

if TYPE_CHECKING:
    from vae_lab.models.trainer import TrainingResult, run_training_suite
    from vae_lab.models.vae import FashionVAE, elbo_loss, kl_divergence

__all__ = [
    "ARTIFACTS_DIR",
    "CANONICAL_PARAM_COUNT",
    "FASHION_MNIST_CLASSES",
    "MODEL_SPECS",
    "MODEL_SPECS_BY_NAME",
    "FashionVAE",
    "ModelSpec",
    "NumpyDecoder",
    "TrainingResult",
    "elbo_loss",
    "kl_divergence",
    "load_decoder_bundle",
    "run_training_suite",
]


def __getattr__(name: str) -> Any:
    """Lazily import PyTorch-backed symbols so lightweight app runtimes never import torch."""
    if name in {"FashionVAE", "elbo_loss", "kl_divergence"}:
        from vae_lab.models import vae

        return getattr(vae, name)
    if name in {"TrainingResult", "run_training_suite"}:
        from vae_lab.models import trainer

        return getattr(trainer, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
