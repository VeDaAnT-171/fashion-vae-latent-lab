"""Canonical 807,700-parameter Fashion-MNIST Variational Autoencoder and beta-ELBO losses."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from vae_lab.config import CANONICAL_LATENT_DIM, CANONICAL_PARAM_COUNT, HIDDEN_DIM, INPUT_DIM


class FashionVAE(nn.Module):
    """Symmetric single-hidden-layer MLP Variational Autoencoder for Fashion-MNIST.

    Architecture (for ``input_dim=784, hidden_dim=512, latent_dim=2``):
    - Encoder: ``Linear(784, 512) -> ReLU -> Linear(512, 4)`` (split into ``mu, logvar``)
    - Decoder: ``Linear(2, 512) -> ReLU -> Linear(512, 784) -> Sigmoid``
    - Exact parameter count: ``807,700``.

    Parameters
    ----------
    input_dim : int, default=784
        Flattened input image dimensionality (28 x 28 = 784).
    hidden_dim : int, default=512
        Hidden layer width for both encoder and decoder.
    latent_dim : int, default=2
        Latent space dimensionality.
    """

    def __init__(
        self,
        input_dim: int = INPUT_DIM,
        hidden_dim: int = HIDDEN_DIM,
        latent_dim: int = CANONICAL_LATENT_DIM,
    ) -> None:
        super().__init__()
        if input_dim <= 0 or hidden_dim <= 0 or latent_dim <= 0:
            raise ValueError("input_dim, hidden_dim, and latent_dim must be positive integers.")

        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.latent_dim = latent_dim

        # Encoder: 784 -> 512 -> 2 * latent_dim
        self.encoder_fc1 = nn.Linear(input_dim, hidden_dim)
        self.encoder_act = nn.ReLU()
        self.encoder_out = nn.Linear(hidden_dim, 2 * latent_dim)

        # Decoder: latent_dim -> 512 -> 784
        self.decoder_fc1 = nn.Linear(latent_dim, hidden_dim)
        self.decoder_act = nn.ReLU()
        self.decoder_out = nn.Linear(hidden_dim, input_dim)

        if (
            input_dim == INPUT_DIM
            and hidden_dim == HIDDEN_DIM
            and latent_dim == CANONICAL_LATENT_DIM
        ):
            total_params = self.count_parameters()
            if total_params != CANONICAL_PARAM_COUNT:
                raise RuntimeError(
                    f"Expected {CANONICAL_PARAM_COUNT} parameters, got {total_params}."
                )

    def count_parameters(self) -> int:
        """Return total number of trainable scalar parameters in the model."""
        return sum(p.numel() for p in self.parameters())

    def encode(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode input images into diagonal Gaussian posterior parameters.

        Parameters
        ----------
        x : torch.Tensor
            Input tensor of shape ``(B, 784)``, ``(B, 1, 28, 28)``, or ``(B, 28, 28)``.

        Returns
        -------
        tuple[torch.Tensor, torch.Tensor]
            Posterior mean ``mu`` and log-variance ``logvar``, each of shape ``(B, latent_dim)``.
        """
        x_flat = x.reshape(-1, self.input_dim)
        h = self.encoder_act(self.encoder_fc1(x_flat))
        stats = self.encoder_out(h)
        mu, logvar = stats.chunk(2, dim=1)
        return mu, logvar

    def reparameterize(
        self,
        mu: torch.Tensor,
        logvar: torch.Tensor,
        deterministic: bool = False,
    ) -> torch.Tensor:
        """Sample ``z ~ N(mu, diag(exp(logvar)))`` via the reparameterisation trick.

        Parameters
        ----------
        mu : torch.Tensor
            Posterior mean of shape ``(B, latent_dim)``.
        logvar : torch.Tensor
            Posterior log-variance of shape ``(B, latent_dim)``.
        deterministic : bool, default=False
            If True (and typically in ``.eval()`` mode), returns ``mu`` directly without noise.

        Returns
        -------
        torch.Tensor
            Sampled (or deterministic) latent codes of shape ``(B, latent_dim)``.
        """
        if deterministic and not self.training:
            return mu
        if deterministic:
            return mu
        logvar_clamped = torch.clamp(logvar, min=-30.0, max=20.0)
        std = torch.exp(0.5 * logvar_clamped)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode_logits(self, z: torch.Tensor) -> torch.Tensor:
        """Map latent codes ``z`` to raw pre-sigmoid decoder logits of shape ``(B, input_dim)``."""
        h = self.decoder_act(self.decoder_fc1(z))
        return self.decoder_out(h)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """Decode latent codes ``z`` into reconstructed pixel probabilities in ``[0, 1]``.

        Parameters
        ----------
        z : torch.Tensor
            Latent tensor of shape ``(B, latent_dim)``.

        Returns
        -------
        torch.Tensor
            Reconstructed flattened images of shape ``(B, input_dim)``.
        """
        return torch.sigmoid(self.decode_logits(z))

    def forward(
        self,
        x: torch.Tensor,
        deterministic: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run full encode -> reparameterise -> decode pass.

        Parameters
        ----------
        x : torch.Tensor
            Input images of shape ``(B, 784)`` or ``(B, 1, 28, 28)``.
        deterministic : bool, default=False
            Whether to return deterministic ``mu`` instead of sampling ``z``.

        Returns
        -------
        tuple[torch.Tensor, torch.Tensor, torch.Tensor]
            ``(recon_x, mu, logvar)`` where ``recon_x`` has shape ``(B, input_dim)``.
        """
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar, deterministic=deterministic)
        recon_x = self.decode(z)
        return recon_x, mu, logvar

    def forward_with_logits(
        self,
        x: torch.Tensor,
        deterministic: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run forward pass also returning pre-sigmoid logits for numerically stable BCE."""
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar, deterministic=deterministic)
        logits = self.decode_logits(z)
        recon_x = torch.sigmoid(logits)
        return recon_x, logits, mu, logvar

    def export_decoder_weights(self, dtype: np.dtype | type = np.float16) -> dict[str, np.ndarray]:
        """Extract decoder MLP weights transposed for right-multiplication in NumPy.

        Parameters
        ----------
        dtype : numpy dtype, default=np.float16
            Storage precision for exported weight matrices and biases.

        Returns
        -------
        dict[str, np.ndarray]
            Dictionary containing ``W1``, ``b1``, ``W2``, ``b2``.
        """
        w1 = self.decoder_fc1.weight.detach().cpu().numpy().T.astype(dtype)
        b1 = self.decoder_fc1.bias.detach().cpu().numpy().astype(dtype)
        w2 = self.decoder_out.weight.detach().cpu().numpy().T.astype(dtype)
        b2 = self.decoder_out.bias.detach().cpu().numpy().astype(dtype)
        return {"W1": w1, "b1": b1, "W2": w2, "b2": b2}


def kl_divergence(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
    """Compute closed-form per-sample KL divergence ``D_KL(q(z|x) || N(0, I))``.

    Parameters
    ----------
    mu : torch.Tensor
        Posterior mean of shape ``(B, D)``.
    logvar : torch.Tensor
        Posterior log-variance of shape ``(B, D)``.

    Returns
    -------
    torch.Tensor
        Non-negative per-sample KL divergence in nats, shape ``(B,)``.
    """
    logvar_safe = torch.clamp(logvar, min=-30.0, max=20.0)
    return -0.5 * torch.sum(1.0 + logvar_safe - mu.pow(2) - torch.exp(logvar_safe), dim=1)


def binary_cross_entropy(
    recon_x: torch.Tensor,
    x: torch.Tensor,
    logits: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute per-sample summed binary cross-entropy distortion in nats.

    Parameters
    ----------
    recon_x : torch.Tensor
        Reconstructed probabilities in ``[0, 1]`` of shape ``(B, 784)``.
    x : torch.Tensor
        Ground-truth pixels in ``[0, 1]`` of shape ``(B, 784)`` or ``(B, 1, 28, 28)``.
    logits : torch.Tensor | None, optional
        Optional raw pre-sigmoid logits for log-sum-exp numerical stability.

    Returns
    -------
    torch.Tensor
        Per-sample BCE loss summed across pixels, shape ``(B,)``.
    """
    x_flat = x.reshape(x.shape[0], -1)
    if logits is not None:
        return F.binary_cross_entropy_with_logits(logits, x_flat, reduction="none").sum(dim=1)
    recon_safe = torch.clamp(recon_x.reshape(recon_x.shape[0], -1), min=1e-7, max=1.0 - 1e-7)
    return F.binary_cross_entropy(recon_safe, x_flat, reduction="none").sum(dim=1)


def elbo_loss(
    recon_x: torch.Tensor,
    x: torch.Tensor,
    mu: torch.Tensor,
    logvar: torch.Tensor,
    beta: float = 1.0,
    logits: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute batch-averaged negative beta-ELBO loss and its components.

    Parameters
    ----------
    recon_x : torch.Tensor
        Reconstructed probabilities of shape ``(B, 784)``.
    x : torch.Tensor
        Target images of shape ``(B, 784)`` or ``(B, 1, 28, 28)``.
    mu : torch.Tensor
        Posterior mean of shape ``(B, D)``.
    logvar : torch.Tensor
        Posterior log-variance of shape ``(B, D)``.
    beta : float, default=1.0
        KL regularisation coefficient.
    logits : torch.Tensor | None, optional
        Optional pre-sigmoid logits for exact numerical stability.

    Returns
    -------
    tuple[torch.Tensor, torch.Tensor, torch.Tensor]
        ``(total_loss, mean_bce, mean_kl)`` scalar tensors averaged over the batch.
    """
    bce_per_sample = binary_cross_entropy(recon_x=recon_x, x=x, logits=logits)
    kl_per_sample = kl_divergence(mu=mu, logvar=logvar)
    mean_bce = bce_per_sample.mean()
    mean_kl = kl_per_sample.mean()
    total_loss = mean_bce + beta * mean_kl
    return total_loss, mean_bce, mean_kl
