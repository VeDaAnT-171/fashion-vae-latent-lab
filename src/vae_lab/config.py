"""Configuration constants and model specifications for the Fashion VAE Latent Lab."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]
ARTIFACTS_DIR: Path = PROJECT_ROOT / "artifacts"
DATA_DIR: Path = PROJECT_ROOT / "data"

SEED: int = 42
INPUT_DIM: int = 784
IMAGE_SHAPE: tuple[int, int] = (28, 28)
HIDDEN_DIM: int = 512
CANONICAL_LATENT_DIM: int = 2
CANONICAL_PARAM_COUNT: int = 807_700

BATCH_SIZE: int = 128
LEARNING_RATE: float = 1e-3
DEFAULT_EPOCHS: int = 15

MANIFOLD_GRID_SIZE: int = 12
MANIFOLD_UNIFORM_BOUNDS: tuple[float, float] = (-3.0, 3.0)
MANIFOLD_QUANTILE_BOUNDS: tuple[float, float] = (0.05, 0.95)
PROJECTION_SAMPLE_COUNT: int = 3_000

FASHION_MNIST_CLASSES: tuple[str, ...] = (
    "T-shirt/top",
    "Trouser",
    "Pullover",
    "Dress",
    "Coat",
    "Sandal",
    "Shirt",
    "Sneaker",
    "Bag",
    "Ankle boot",
)

CLASS_COLOR_PALETTE: tuple[str, ...] = (
    "#38BDF8",  # T-shirt/top - sky
    "#A78BFA",  # Trouser - violet
    "#34D399",  # Pullover - emerald
    "#F472B6",  # Dress - pink
    "#FBBF24",  # Coat - amber
    "#FB7185",  # Sandal - rose
    "#60A5FA",  # Shirt - blue
    "#2DD4BF",  # Sneaker - teal
    "#F97316",  # Bag - orange
    "#E879F9",  # Ankle boot - fuchsia
)


@dataclass(frozen=True)
class ModelSpec:
    """Configuration for a trained VAE/AE benchmark model.

    Attributes
    ----------
    name : str
        Unique identifier used across artifact files and dashboards.
    display_name : str
        Human-readable label for charts and UI selectors.
    latent_dim : int
        Dimensionality of the latent bottleneck.
    beta : float
        Weight applied to the KL divergence regularisation term.
    hidden_dim : int
        Width of the symmetric encoder and decoder hidden layers.
    epochs : int
        Number of training epochs.
    kl_warmup_epochs : int
        Number of initial epochs over which beta ramps linearly from 0 to target.
    deterministic_training : bool
        If True, bypasses reparameterisation noise during training (pure AE).
    """

    name: str
    display_name: str
    latent_dim: int
    beta: float
    hidden_dim: int = HIDDEN_DIM
    epochs: int = DEFAULT_EPOCHS
    kl_warmup_epochs: int = 0
    deterministic_training: bool = False


MODEL_SPECS: tuple[ModelSpec, ...] = (
    ModelSpec(
        name="ae_beta0",
        display_name="Deterministic AE (β=0.0)",
        latent_dim=2,
        beta=0.0,
        deterministic_training=False,
    ),
    ModelSpec(
        name="vae_beta1",
        display_name="Standard VAE (β=1.0)",
        latent_dim=2,
        beta=1.0,
    ),
    ModelSpec(
        name="vae_beta4",
        display_name="Disentangled β-VAE (β=4.0)",
        latent_dim=2,
        beta=4.0,
    ),
    ModelSpec(
        name="vae_d16",
        display_name="16D VAE (β=1.0)",
        latent_dim=16,
        beta=1.0,
    ),
)

MODEL_SPECS_BY_NAME: dict[str, ModelSpec] = {spec.name: spec for spec in MODEL_SPECS}
TWO_D_MODEL_NAMES: tuple[str, ...] = ("vae_beta1", "ae_beta0", "vae_beta4")
