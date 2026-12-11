"""Standalone pure-NumPy VAE decoder for millisecond inference without PyTorch."""

from __future__ import annotations

from pathlib import Path

import numpy as np


def _stable_sigmoid(x: np.ndarray) -> np.ndarray:
    """Numerically stable elementwise logistic sigmoid."""
    x_safe = np.clip(x, -88.0, 88.0)
    pos_mask = x_safe >= 0.0
    out = np.empty_like(x_safe, dtype=np.float32)
    out[pos_mask] = 1.0 / (1.0 + np.exp(-x_safe[pos_mask]))
    exp_neg = np.exp(x_safe[~pos_mask])
    out[~pos_mask] = exp_neg / (1.0 + exp_neg)
    return out


class NumpyDecoder:
    """Pure-NumPy two-layer MLP decoder matching ``FashionVAE.decode``.

    Parameters
    ----------
    w1 : np.ndarray
        First linear weight matrix of shape ``(latent_dim, hidden_dim)``.
    b1 : np.ndarray
        First linear bias vector of shape ``(hidden_dim,)``.
    w2 : np.ndarray
        Output linear weight matrix of shape ``(hidden_dim, 784)``.
    b2 : np.ndarray
        Output linear bias vector of shape ``(784,)``.
    image_shape : tuple[int, int], default=(28, 28)
        Target 2D spatial resolution of decoded images.
    """

    def __init__(
        self,
        w1: np.ndarray,
        b1: np.ndarray,
        w2: np.ndarray,
        b2: np.ndarray,
        image_shape: tuple[int, int] = (28, 28),
    ) -> None:
        self.W1: np.ndarray = np.asarray(w1, dtype=np.float32)
        self.b1: np.ndarray = np.asarray(b1, dtype=np.float32)
        self.W2: np.ndarray = np.asarray(w2, dtype=np.float32)
        self.b2: np.ndarray = np.asarray(b2, dtype=np.float32)
        self.image_shape = image_shape

        if self.W1.ndim != 2 or self.W2.ndim != 2:
            raise ValueError("Decoder weights W1 and W2 must be 2D matrices.")
        if self.W1.shape[1] != self.b1.shape[0] or self.W1.shape[1] != self.W2.shape[0]:
            raise ValueError("Incompatible hidden dimensions across W1, b1, and W2.")
        if self.W2.shape[1] != self.b2.shape[0]:
            raise ValueError("Incompatible output dimensions between W2 and b2.")
        expected_pixels = image_shape[0] * image_shape[1]
        if self.b2.shape[0] != expected_pixels:
            raise ValueError(
                f"Output dimension {self.b2.shape[0]} does not match image_shape {image_shape}."
            )

    @property
    def latent_dim(self) -> int:
        """Return latent input dimensionality expected by the decoder."""
        return int(self.W1.shape[0])

    @classmethod
    def from_weights_dict(cls, weights: dict[str, np.ndarray]) -> NumpyDecoder:
        """Instantiate decoder from a dictionary containing ``W1, b1, W2, b2``."""
        return cls(
            w1=weights["W1"],
            b1=weights["b1"],
            w2=weights["W2"],
            b2=weights["b2"],
        )

    def decode_flat(self, z: np.ndarray) -> np.ndarray:
        """Decode latent coordinates ``z`` into flattened pixel vectors in ``[0, 1]``.

        Parameters
        ----------
        z : np.ndarray
            Latent coordinates of shape ``(N, latent_dim)`` or ``(latent_dim,)``.

        Returns
        -------
        np.ndarray
            Flattened images of shape ``(N, 784)`` with dtype ``float32`` in ``[0, 1]``.
        """
        z_arr = np.asarray(z, dtype=np.float32)
        if z_arr.ndim == 1:
            z_arr = z_arr[np.newaxis, :]
        if z_arr.ndim != 2 or z_arr.shape[1] != self.latent_dim:
            raise ValueError(
                f"Expected z with shape (N, {self.latent_dim}), got {z_arr.shape}."
            )

        hidden = np.maximum(0.0, z_arr @ self.W1 + self.b1)
        logits = hidden @ self.W2 + self.b2
        probs = _stable_sigmoid(logits)
        return np.clip(probs, 0.0, 1.0)

    def decode(self, z: np.ndarray) -> np.ndarray:
        """Decode latent coordinates ``z`` into ``(N, 28, 28)`` grayscale images in ``[0, 1]``.

        Parameters
        ----------
        z : np.ndarray
            Latent coordinates of shape ``(N, latent_dim)`` or ``(latent_dim,)``.

        Returns
        -------
        np.ndarray
            Decoded grayscale images of shape ``(N, 28, 28)`` in ``[0, 1]``.
        """
        flat = self.decode_flat(z)
        return flat.reshape(flat.shape[0], self.image_shape[0], self.image_shape[1])


def save_decoder_bundle(
    decoders: dict[str, dict[str, np.ndarray]],
    output_path: Path | str,
) -> Path:
    """Save multiple named model decoders into a single compressed ``.npz`` archive.

    Parameters
    ----------
    decoders : dict[str, dict[str, np.ndarray]]
        Mapping from model name to weight dicts ``{W1, b1, W2, b2}``.
    output_path : Path | str
        Destination ``.npz`` file path.

    Returns
    -------
    Path
        Written archive path.
    """
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, np.ndarray] = {}
    for model_name, weights in decoders.items():
        for key in ("W1", "b1", "W2", "b2"):
            payload[f"{model_name}__{key}"] = np.asarray(weights[key])
    np.savez_compressed(path, **payload)
    return path


def load_decoder_bundle(npz_path: Path | str) -> dict[str, NumpyDecoder]:
    """Load all named ``NumpyDecoder`` instances from a packed ``.npz`` archive.

    Parameters
    ----------
    npz_path : Path | str
        Path to ``decoders_fp16.npz`` created by :func:`save_decoder_bundle`.

    Returns
    -------
    dict[str, NumpyDecoder]
        Mapping from model name to initialised :class:`NumpyDecoder`.
    """
    path = Path(npz_path)
    if not path.exists():
        raise FileNotFoundError(f"Decoder weights archive not found: {path}")

    grouped: dict[str, dict[str, np.ndarray]] = {}
    with np.load(path, allow_pickle=False) as archive:
        for full_key in archive.files:
            if "__" not in full_key:
                continue
            model_name, weight_key = full_key.split("__", maxsplit=1)
            grouped.setdefault(model_name, {})[weight_key] = archive[full_key]

    return {
        model_name: NumpyDecoder.from_weights_dict(weights)
        for model_name, weights in grouped.items()
    }
