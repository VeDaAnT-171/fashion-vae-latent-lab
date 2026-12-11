"""Latent space vector arithmetic, LERP/SLERP morphing, centroids, and nearest neighbours."""

from __future__ import annotations

from typing import Any, Literal

import numpy as np

from vae_lab.config import FASHION_MNIST_CLASSES
from vae_lab.models.numpy_decoder import NumpyDecoder


def compute_class_centroids(
    z: np.ndarray,
    labels: np.ndarray,
    class_names: tuple[str, ...] = FASHION_MNIST_CLASSES,
) -> dict[str, dict[str, Any]]:
    """Compute per-class empirical mean, covariance, and sample counts in latent space.

    Parameters
    ----------
    z : np.ndarray
        Encoded latent coordinates of shape ``(N, D)``.
    labels : np.ndarray
        Integer class labels of shape ``(N,)``.
    class_names : tuple[str, ...], default=FASHION_MNIST_CLASSES
        Ordered mapping from label index to class display name.

    Returns
    -------
    dict[str, dict[str, Any]]
        Dictionary keyed by class name with ``label``, ``count``, ``mean``, ``std``, and ``cov``.
    """
    z_arr = np.asarray(z, dtype=np.float64)
    labels_arr = np.asarray(labels, dtype=np.int64)
    if z_arr.ndim != 2 or labels_arr.ndim != 1 or z_arr.shape[0] != labels_arr.shape[0]:
        raise ValueError("z must be (N, D) and labels must be (N,) with matching N.")

    centroids: dict[str, dict[str, Any]] = {}
    for class_idx, class_name in enumerate(class_names):
        mask = labels_arr == class_idx
        subset = z_arr[mask]
        if subset.shape[0] == 0:
            raise ValueError(f"No samples found for class {class_idx} ({class_name}).")
        mean = subset.mean(axis=0)
        cov = (
            np.cov(subset, rowvar=False)
            if subset.shape[0] > 1
            else np.zeros((z_arr.shape[1], z_arr.shape[1]))
        )
        cov = np.atleast_2d(cov)
        std = subset.std(axis=0)
        centroids[class_name] = {
            "label": int(class_idx),
            "count": int(subset.shape[0]),
            "mean": [float(v) for v in mean],
            "std": [float(v) for v in std],
            "cov": [[float(c) for c in row] for row in cov],
        }
    return centroids


def linear_interpolate(
    z_start: np.ndarray,
    z_end: np.ndarray,
    steps: int = 8,
) -> np.ndarray:
    """Linearly interpolate (LERP) between two latent vectors across ``steps`` frames.

    Parameters
    ----------
    z_start : np.ndarray
        Starting latent vector of shape ``(D,)``.
    z_end : np.ndarray
        Ending latent vector of shape ``(D,)``.
    steps : int, default=8
        Number of trajectory points including both endpoints.

    Returns
    -------
    np.ndarray
        Interpolated trajectory of shape ``(steps, D)``.
    """
    if steps < 2:
        raise ValueError("steps must be at least 2 for interpolation.")
    a = np.asarray(z_start, dtype=np.float32).reshape(-1)
    b = np.asarray(z_end, dtype=np.float32).reshape(-1)
    if a.shape != b.shape:
        raise ValueError(f"Shape mismatch: {a.shape} vs {b.shape}.")

    t = np.linspace(0.0, 1.0, steps, dtype=np.float32)[:, np.newaxis]
    path = (1.0 - t) * a[np.newaxis, :] + t * b[np.newaxis, :]
    path[0] = a
    path[-1] = b
    return path


def spherical_interpolate(
    z_start: np.ndarray,
    z_end: np.ndarray,
    steps: int = 8,
) -> np.ndarray:
    """Spherical linear interpolate (SLERP) with linear radial norm interpolation.

    Falls back gracefully to LERP when vectors are near-zero, collinear, or antipodal,
    while always preserving exact start and end coordinates.

    Parameters
    ----------
    z_start : np.ndarray
        Starting latent vector of shape ``(D,)``.
    z_end : np.ndarray
        Ending latent vector of shape ``(D,)``.
    steps : int, default=8
        Number of trajectory points including both endpoints.

    Returns
    -------
    np.ndarray
        SLERP trajectory of shape ``(steps, D)``.
    """
    if steps < 2:
        raise ValueError("steps must be at least 2 for interpolation.")
    a = np.asarray(z_start, dtype=np.float64).reshape(-1)
    b = np.asarray(z_end, dtype=np.float64).reshape(-1)
    if a.shape != b.shape:
        raise ValueError(f"Shape mismatch: {a.shape} vs {b.shape}.")

    norm_a = float(np.linalg.norm(a))
    norm_b = float(np.linalg.norm(b))
    if norm_a < 1e-8 or norm_b < 1e-8:
        return linear_interpolate(a, b, steps=steps)

    unit_a = a / norm_a
    unit_b = b / norm_b
    dot = float(np.clip(np.dot(unit_a, unit_b), -1.0, 1.0))
    omega = float(np.arccos(dot))
    sin_omega = float(np.sin(omega))

    if sin_omega < 1e-6:
        if dot > 0.0:
            return linear_interpolate(a, b, steps=steps)
        # Antipodal case (omega ~ pi): rotate smoothly via a deterministic orthogonal unit axis.
        basis = np.zeros_like(unit_a)
        basis[int(np.argmin(np.abs(unit_a)))] = 1.0
        ortho = basis - np.dot(basis, unit_a) * unit_a
        ortho = ortho / max(1e-12, float(np.linalg.norm(ortho)))
        t_vals = np.linspace(0.0, 1.0, steps, dtype=np.float64)
        radii = (1.0 - t_vals) * norm_a + t_vals * norm_b
        angles = t_vals * np.pi
        dirs = np.cos(angles)[:, None] * unit_a[None, :] + np.sin(angles)[:, None] * ortho[None, :]
        path = (radii[:, None] * dirs).astype(np.float32)
        path[0] = a.astype(np.float32)
        path[-1] = b.astype(np.float32)
        return path

    t_vals = np.linspace(0.0, 1.0, steps, dtype=np.float64)
    w_a = np.sin((1.0 - t_vals) * omega) / sin_omega
    w_b = np.sin(t_vals * omega) / sin_omega
    radii = (1.0 - t_vals) * norm_a + t_vals * norm_b
    dirs = w_a[:, None] * unit_a[None, :] + w_b[:, None] * unit_b[None, :]
    path = (radii[:, None] * dirs).astype(np.float32)
    path[0] = a.astype(np.float32)
    path[-1] = b.astype(np.float32)
    return path


def _extract_centroid_vector(
    centroids: dict[str, Any],
    class_name: str,
) -> np.ndarray:
    """Resolve a centroid vector from either raw ndarray mapping or JSON centroid schema."""
    if class_name not in centroids:
        raise KeyError(f"Unknown class {class_name!r} in centroids dictionary.")
    entry = centroids[class_name]
    if isinstance(entry, dict):
        return np.asarray(entry["mean"], dtype=np.float32)
    return np.asarray(entry, dtype=np.float32)


def morph_latent_path(
    decoder: NumpyDecoder,
    z_start: np.ndarray,
    z_end: np.ndarray,
    steps: int = 8,
    mode: Literal["lerp", "slerp"] = "slerp",
) -> tuple[np.ndarray, np.ndarray]:
    """Interpolate between two latent points and decode every step live in NumPy.

    Parameters
    ----------
    decoder : NumpyDecoder
        Pure-NumPy decoder.
    z_start : np.ndarray
        Start coordinate of shape ``(D,)``.
    z_end : np.ndarray
        End coordinate of shape ``(D,)``.
    steps : int, default=8
        Number of morph frames.
    mode : {'lerp', 'slerp'}, default='slerp'
        Interpolation geometry.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        ``(trajectory, decoded_frames)`` with shapes ``(steps, D)`` and ``(steps, 28, 28)``.
    """
    if mode == "lerp":
        path = linear_interpolate(z_start, z_end, steps=steps)
    elif mode == "slerp":
        path = spherical_interpolate(z_start, z_end, steps=steps)
    else:
        raise ValueError(f"Unsupported interpolation mode: {mode!r}")

    frames = decoder.decode(path)
    return path, frames


def latent_arithmetic(
    centroids: dict[str, Any],
    class_a: str,
    class_b: str,
    class_c: str,
) -> dict[str, np.ndarray]:
    """Compute vector arithmetic ``z_result = z_A - z_B + z_C`` on class centroids.

    Parameters
    ----------
    centroids : dict[str, Any]
        Per-class centroid dictionary.
    class_a : str
        Positive base class name.
    class_b : str
        Subtracted reference class name.
    class_c : str
        Added attribute class name.

    Returns
    -------
    dict[str, np.ndarray]
        Dictionary with ``z_a``, ``z_b``, ``z_c``, and ``z_result``.
    """
    z_a = _extract_centroid_vector(centroids, class_a)
    z_b = _extract_centroid_vector(centroids, class_b)
    z_c = _extract_centroid_vector(centroids, class_c)
    z_result = (z_a - z_b + z_c).astype(np.float32)
    return {
        "z_a": z_a,
        "z_b": z_b,
        "z_c": z_c,
        "z_result": z_result,
    }


def decode_arithmetic(
    decoder: NumpyDecoder,
    centroids: dict[str, Any],
    class_a: str,
    class_b: str,
    class_c: str,
) -> dict[str, np.ndarray]:
    """Evaluate latent arithmetic ``A - B + C`` and decode all four points in NumPy."""
    vectors = latent_arithmetic(centroids, class_a=class_a, class_b=class_b, class_c=class_c)
    stacked = np.stack(
        [vectors["z_a"], vectors["z_b"], vectors["z_c"], vectors["z_result"]],
        axis=0,
    )
    decoded = decoder.decode(stacked)
    return {
        **vectors,
        "img_a": decoded[0],
        "img_b": decoded[1],
        "img_c": decoded[2],
        "img_result": decoded[3],
    }


def find_nearest_samples(
    z_query: np.ndarray,
    z_bank: np.ndarray,
    labels_bank: np.ndarray,
    top_k: int = 5,
    class_names: tuple[str, ...] = FASHION_MNIST_CLASSES,
) -> list[dict[str, Any]]:
    """Find the ``top_k`` closest real encoded test samples to ``z_query``.

    Parameters
    ----------
    z_query : np.ndarray
        Query coordinate of shape ``(D,)``.
    z_bank : np.ndarray
        Reference latent coordinates of shape ``(N, D)``.
    labels_bank : np.ndarray
        Integer labels of shape ``(N,)``.
    top_k : int, default=5
        Number of neighbours to return.
    class_names : tuple[str, ...], default=FASHION_MNIST_CLASSES
        Class names indexed by label.

    Returns
    -------
    list[dict[str, Any]]
        Ranked neighbour summaries with ``index``, ``distance``, ``label``, ``class_name``, ``z``.
    """
    query = np.asarray(z_query, dtype=np.float32).reshape(1, -1)
    bank = np.asarray(z_bank, dtype=np.float32)
    labels = np.asarray(labels_bank, dtype=np.int64)
    k = min(max(1, top_k), bank.shape[0])

    dists = np.linalg.norm(bank - query, axis=1)
    nearest_idx = np.argpartition(dists, kth=k - 1)[:k]
    nearest_idx = nearest_idx[np.argsort(dists[nearest_idx])]

    return [
        {
            "bank_index": int(idx),
            "distance": float(dists[idx]),
            "label": int(labels[idx]),
            "class_name": class_names[int(labels[idx])],
            "z": bank[idx],
        }
        for idx in nearest_idx
    ]
