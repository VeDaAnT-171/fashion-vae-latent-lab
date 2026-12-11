"""Unit tests verifying pure-NumPy decoder parity with PyTorch FashionVAE.decode."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from vae_lab.models.numpy_decoder import NumpyDecoder, load_decoder_bundle, save_decoder_bundle
from vae_lab.models.vae import FashionVAE


def test_numpy_decoder_fp32_parity_with_pytorch() -> None:
    """FP32 NumPy decoder matches PyTorch FashionVAE.decode within 1e-5."""
    torch.manual_seed(42)
    model = FashionVAE(input_dim=784, hidden_dim=512, latent_dim=2)
    model.eval()

    weights_fp32 = model.export_decoder_weights(dtype=np.float32)
    np_decoder = NumpyDecoder.from_weights_dict(weights_fp32)

    rng = np.random.default_rng(42)
    z_np = rng.normal(0.0, 3.0, size=(64, 2)).astype(np.float32)

    with torch.no_grad():
        torch_out = model.decode(torch.from_numpy(z_np)).numpy().reshape(-1, 28, 28)
    np_out = np_decoder.decode(z_np)

    assert np_out.shape == (64, 28, 28)
    assert np.all((np_out >= 0.0) & (np_out <= 1.0))
    assert np.max(np.abs(torch_out - np_out)) < 1e-6


def test_numpy_decoder_fp16_bundle_roundtrip_parity(tmp_path: Path) -> None:
    """FP16 compressed bundle round-trips cleanly and matches PyTorch within 1e-3."""
    torch.manual_seed(7)
    model = FashionVAE(input_dim=784, hidden_dim=512, latent_dim=2)
    model.eval()

    weights_fp16 = model.export_decoder_weights(dtype=np.float16)
    bundle_path = save_decoder_bundle({"vae_beta1": weights_fp16}, tmp_path / "decoders.npz")
    loaded = load_decoder_bundle(bundle_path)
    assert "vae_beta1" in loaded

    rng = np.random.default_rng(7)
    z_np = rng.normal(0.0, 2.0, size=(128, 2)).astype(np.float32)

    with torch.no_grad():
        torch_out = model.decode(torch.from_numpy(z_np)).numpy().reshape(-1, 28, 28)
    np_out = loaded["vae_beta1"].decode(z_np)

    assert np.all((np_out >= 0.0) & (np_out <= 1.0))
    assert np.max(np.abs(torch_out - np_out)) < 1e-3


def test_numpy_decoder_single_vector_and_validation() -> None:
    """Single 1D latent coordinate decodes to (1, 28, 28); invalid shapes raise ValueError."""
    model = FashionVAE(latent_dim=2)
    decoder = NumpyDecoder.from_weights_dict(model.export_decoder_weights(dtype=np.float32))

    single = decoder.decode(np.array([0.25, -0.75], dtype=np.float32))
    assert single.shape == (1, 28, 28)
    assert np.all((single >= 0.0) & (single <= 1.0))

    with pytest.raises(ValueError):
        decoder.decode(np.zeros((4, 3), dtype=np.float32))


def test_numpy_decoder_zero_torch_import() -> None:
    """Importing NumpyDecoder in a clean interpreter does not import torch."""
    code = (
        "import sys; "
        "from vae_lab.models.numpy_decoder import NumpyDecoder; "
        "assert 'torch' not in sys.modules, 'torch must not be imported by numpy_decoder'"
    )
    proc = subprocess.run([sys.executable, "-c", code], check=False, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
