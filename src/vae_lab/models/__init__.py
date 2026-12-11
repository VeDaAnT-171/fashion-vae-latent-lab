"""Model definitions, deterministic CPU trainer, and pure-NumPy inference decoders."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from vae_lab.models.numpy_decoder import NumpyDecoder, load_decoder_bundle

if TYPE_CHECKING:
    from vae_lab.models.trainer import TrainingResult, run_training_suite, train_vae
    from vae_lab.models.vae import FashionVAE, binary_cross_entropy, elbo_loss, kl_divergence

__all__ = [
    "FashionVAE",
    "NumpyDecoder",
    "TrainingResult",
    "binary_cross_entropy",
    "elbo_loss",
    "kl_divergence",
    "load_decoder_bundle",
    "run_training_suite",
    "train_vae",
]


def __getattr__(name: str) -> Any:
    """Lazily resolve PyTorch model and trainer exports without forcing torch import."""
    if name in {"FashionVAE", "binary_cross_entropy", "elbo_loss", "kl_divergence"}:
        from vae_lab.models import vae

        return getattr(vae, name)
    if name in {"TrainingResult", "run_training_suite", "train_vae"}:
        from vae_lab.models import trainer

        return getattr(trainer, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
