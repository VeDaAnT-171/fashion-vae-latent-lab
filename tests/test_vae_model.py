"""Unit tests for FashionVAE architecture, closed-form KL, reparameterisation, and beta-ELBO."""

from __future__ import annotations

import torch

from vae_lab.config import CANONICAL_PARAM_COUNT
from vae_lab.models.vae import FashionVAE, elbo_loss, kl_divergence


def test_canonical_parameter_count() -> None:
    """FashionVAE(784, 512, 2) must reproduce the exact 807,700 parameter architecture."""
    model = FashionVAE(input_dim=784, hidden_dim=512, latent_dim=2)
    assert model.count_parameters() == CANONICAL_PARAM_COUNT
    assert sum(p.numel() for p in model.parameters()) == 807_700


def test_forward_shapes_and_pixel_bounds() -> None:
    """Forward pass accepts flattened and 4D image tensors and outputs [0, 1] probabilities."""
    model = FashionVAE(input_dim=784, hidden_dim=512, latent_dim=2)
    x_flat = torch.rand(16, 784)
    x_img = torch.rand(16, 1, 28, 28)

    recon_flat, mu_flat, logvar_flat = model(x_flat)
    recon_img, mu_img, logvar_img = model(x_img)

    assert recon_flat.shape == (16, 784)
    assert mu_flat.shape == (16, 2)
    assert logvar_flat.shape == (16, 2)
    assert recon_img.shape == (16, 784)
    assert torch.all((recon_flat >= 0.0) & (recon_flat <= 1.0))
    assert torch.all((recon_img >= 0.0) & (recon_img <= 1.0))


def test_kl_divergence_zero_at_standard_normal_and_non_negative() -> None:
    """KL divergence is exactly 0 at N(0, I) and >= 0 for all random inputs."""
    zeros_mu = torch.zeros(12, 2)
    zeros_logvar = torch.zeros(12, 2)
    kl_zero = kl_divergence(zeros_mu, zeros_logvar)
    assert torch.allclose(kl_zero, torch.zeros(12), atol=1e-7)

    torch.manual_seed(42)
    for _ in range(10):
        mu = torch.randn(32, 8) * 3.0
        logvar = torch.randn(32, 8) * 4.0
        kl = kl_divergence(mu, logvar)
        assert kl.shape == (32,)
        assert torch.all(torch.isfinite(kl))
        assert torch.all(kl >= 0.0)


def test_reparameterize_gradient_flow_and_deterministic_eval() -> None:
    """Reparameterisation passes non-zero gradients to both mu and logvar, and honors eval mode."""
    torch.manual_seed(42)
    model = FashionVAE(latent_dim=2)
    mu = torch.randn(8, 2, requires_grad=True)
    logvar = torch.randn(8, 2, requires_grad=True)

    model.train()
    z = model.reparameterize(mu, logvar, deterministic=False)
    loss = (z**2).sum()
    loss.backward()

    assert mu.grad is not None and torch.all(torch.isfinite(mu.grad))
    assert logvar.grad is not None and torch.all(torch.isfinite(logvar.grad))
    assert float(mu.grad.abs().sum()) > 0.0
    assert float(logvar.grad.abs().sum()) > 0.0

    model.eval()
    z_det = model.reparameterize(mu.detach(), logvar.detach(), deterministic=True)
    assert torch.equal(z_det, mu.detach())


def test_elbo_loss_beta_weighting_and_backward() -> None:
    """Negative beta-ELBO equals BCE + beta * KL and backpropagates cleanly."""
    torch.manual_seed(42)
    model = FashionVAE(latent_dim=2)
    x = torch.rand(10, 784)

    recon_x, logits, mu, logvar = model.forward_with_logits(x, deterministic=False)
    loss_b0, bce_b0, kl_b0 = elbo_loss(recon_x, x, mu, logvar, beta=0.0, logits=logits)
    loss_b4, bce_b4, kl_b4 = elbo_loss(recon_x, x, mu, logvar, beta=4.0, logits=logits)

    assert torch.isclose(loss_b0, bce_b0, atol=1e-6)
    assert torch.isclose(loss_b4, bce_b4 + 4.0 * kl_b4, atol=1e-5)

    loss_b4.backward()
    for param in model.parameters():
        assert param.grad is not None
        assert torch.all(torch.isfinite(param.grad))
