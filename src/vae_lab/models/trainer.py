"""Deterministic CPU trainer for Fashion-MNIST VAE and beta-VAE ablation models."""

from __future__ import annotations

import math
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset
from torchvision import datasets

from vae_lab.config import (
    BATCH_SIZE,
    DATA_DIR,
    INPUT_DIM,
    LEARNING_RATE,
    MODEL_SPECS,
    SEED,
    ModelSpec,
)
from vae_lab.models.vae import FashionVAE, elbo_loss


def set_seed(seed: int = SEED) -> None:
    """Seed Python, NumPy, and PyTorch RNGs for reproducible CPU training."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_fashion_mnist(
    data_dir: Path | str = DATA_DIR,
    batch_size: int = BATCH_SIZE,
    seed: int = SEED,
) -> tuple[DataLoader, DataLoader]:
    """Load Fashion-MNIST train (60,000) and test (10,000) DataLoaders.

    Pre-converts IDX uint8 images once into contiguous ``float32`` tensors in ``[0, 1]``
    to eliminate per-epoch PIL conversion overhead on CPU.

    Parameters
    ----------
    data_dir : Path | str, default=DATA_DIR
        Directory where Fashion-MNIST IDX files are cached or downloaded.
    batch_size : int, default=128
        Mini-batch size for both train and evaluation loaders.
    seed : int, default=42
        Random seed used for deterministic training batch shuffling.

    Returns
    -------
    tuple[DataLoader, DataLoader]
        ``(train_loader, test_loader)`` yielding ``(images, labels)`` in ``[0, 1]``.
    """
    root = Path(data_dir)
    train_raw = datasets.FashionMNIST(root=root, train=True, download=True)
    test_raw = datasets.FashionMNIST(root=root, train=False, download=True)

    train_x = train_raw.data.unsqueeze(1).to(torch.float32) / 255.0
    test_x = test_raw.data.unsqueeze(1).to(torch.float32) / 255.0
    train_ds = TensorDataset(train_x, train_raw.targets)
    test_ds = TensorDataset(test_x, test_raw.targets)

    generator = torch.Generator()
    generator.manual_seed(seed)

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        generator=generator,
        num_workers=0,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
    )
    return train_loader, test_loader


def _iter_batches(
    loader: DataLoader,
    shuffle: bool = False,
    generator: torch.Generator | None = None,
):
    """Iterate mini-batches efficiently via contiguous slicing when backed by TensorDataset."""
    dataset = loader.dataset
    batch_size = loader.batch_size or BATCH_SIZE
    if isinstance(dataset, TensorDataset) and len(dataset.tensors) >= 1:
        x_tensor = dataset.tensors[0]
        n_samples = x_tensor.shape[0]
        if shuffle:
            perm = torch.randperm(n_samples, generator=generator)
            for start in range(0, n_samples, batch_size):
                idx = perm[start : start + batch_size]
                yield x_tensor[idx]
        else:
            for start in range(0, n_samples, batch_size):
                yield x_tensor[start : start + batch_size]
        return

    for images, _ in loader:
        yield images


def compute_effective_beta(
    target_beta: float,
    epoch: int,
    total_epochs: int,
    kl_warmup_epochs: int = 0,
    warmup_mode: Literal["none", "linear", "cyclical"] = "linear",
    n_cycles: int = 3,
) -> float:
    """Compute the KL weight for the current epoch given an optional warmup schedule.

    Parameters
    ----------
    target_beta : float
        Target steady-state beta multiplier.
    epoch : int
        1-indexed current training epoch.
    total_epochs : int
        Total number of training epochs.
    kl_warmup_epochs : int, default=0
        Number of warmup epochs for linear warmup; 0 disables warmup.
    warmup_mode : {'none', 'linear', 'cyclical'}, default='linear'
        Schedule strategy when warmup is active.
    n_cycles : int, default=3
        Number of cycles when ``warmup_mode='cyclical'``.

    Returns
    -------
    float
        Effective beta coefficient for the current epoch.
    """
    if target_beta == 0.0 or warmup_mode == "none":
        return float(target_beta)
    if warmup_mode == "linear":
        if kl_warmup_epochs <= 0:
            return float(target_beta)
        progress = min(1.0, max(0.0, epoch / float(kl_warmup_epochs)))
        return float(target_beta * progress)
    if warmup_mode == "cyclical":
        cycle_len = max(1.0, total_epochs / float(max(1, n_cycles)))
        phase = ((epoch - 1) % cycle_len) / cycle_len
        ramp = min(1.0, 2.0 * phase) if phase < 0.5 else 1.0
        return float(target_beta * ramp)
    raise ValueError(f"Unsupported warmup_mode: {warmup_mode}")


@dataclass
class TrainingResult:
    """Container holding a trained model and its per-epoch training/validation history."""

    spec: ModelSpec
    model: FashionVAE
    history: pd.DataFrame


def evaluate_epoch(
    model: FashionVAE,
    loader: DataLoader,
    beta: float,
    device: torch.device,
    deterministic: bool = True,
) -> dict[str, float]:
    """Evaluate average total loss, BCE, and KL divergence over a DataLoader."""
    model.eval()
    total_samples = 0
    sum_total = 0.0
    sum_bce = 0.0
    sum_kl = 0.0

    with torch.no_grad():
        for images in _iter_batches(loader, shuffle=False):
            images = images.to(device)
            batch_n = images.shape[0]
            recon_x, logits, mu, logvar = model.forward_with_logits(
                images, deterministic=deterministic
            )
            loss, bce, kl = elbo_loss(
                recon_x=recon_x,
                x=images,
                mu=mu,
                logvar=logvar,
                beta=beta,
                logits=logits,
            )
            sum_total += float(loss.item()) * batch_n
            sum_bce += float(bce.item()) * batch_n
            sum_kl += float(kl.item()) * batch_n
            total_samples += batch_n

    denom = max(1, total_samples)
    return {
        "total_loss": sum_total / denom,
        "bce": sum_bce / denom,
        "kl": sum_kl / denom,
    }


def train_vae(
    spec: ModelSpec,
    train_loader: DataLoader,
    test_loader: DataLoader,
    lr: float = LEARNING_RATE,
    seed: int = SEED,
    warmup_mode: Literal["none", "linear", "cyclical"] = "linear",
    device: torch.device | None = None,
    verbose: bool = True,
) -> TrainingResult:
    """Train a single ``FashionVAE`` model according to its ``ModelSpec``.

    Parameters
    ----------
    spec : ModelSpec
        Model configuration specifying ``latent_dim``, ``beta``, and ``epochs``.
    train_loader : DataLoader
        Training set DataLoader.
    test_loader : DataLoader
        Validation/test set DataLoader evaluated after each epoch.
    lr : float, default=1e-3
        Adam optimiser learning rate.
    seed : int, default=42
        Random seed reset before model initialisation.
    warmup_mode : {'none', 'linear', 'cyclical'}, default='linear'
        Optional KL warmup policy.
    device : torch.device | None, optional
        Target execution device; defaults to CPU.
    verbose : bool, default=True
        Whether to print per-epoch progress logs.

    Returns
    -------
    TrainingResult
        Trained model alongside a DataFrame of per-epoch training and test metrics.
    """
    set_seed(seed)
    target_device = device or torch.device("cpu")
    model = FashionVAE(
        input_dim=INPUT_DIM,
        hidden_dim=spec.hidden_dim,
        latent_dim=spec.latent_dim,
    ).to(target_device)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    batch_gen = torch.Generator().manual_seed(seed)
    records: list[dict[str, float | int | str]] = []

    for epoch in range(1, spec.epochs + 1):
        t0 = time.perf_counter()
        eff_beta = compute_effective_beta(
            target_beta=spec.beta,
            epoch=epoch,
            total_epochs=spec.epochs,
            kl_warmup_epochs=spec.kl_warmup_epochs,
            warmup_mode=warmup_mode,
        )

        model.train()
        train_samples = 0
        sum_train_total = 0.0
        sum_train_bce = 0.0
        sum_train_kl = 0.0

        for images in _iter_batches(train_loader, shuffle=True, generator=batch_gen):
            images = images.to(target_device)
            batch_n = images.shape[0]
            optimizer.zero_grad(set_to_none=True)

            recon_x, logits, mu, logvar = model.forward_with_logits(
                images, deterministic=spec.deterministic_training
            )
            loss, bce, kl = elbo_loss(
                recon_x=recon_x,
                x=images,
                mu=mu,
                logvar=logvar,
                beta=eff_beta,
                logits=logits,
            )
            if not math.isfinite(float(loss.item())):
                raise RuntimeError(f"Non-finite loss encountered for {spec.name} at epoch {epoch}.")

            loss.backward()
            optimizer.step()

            sum_train_total += float(loss.item()) * batch_n
            sum_train_bce += float(bce.item()) * batch_n
            sum_train_kl += float(kl.item()) * batch_n
            train_samples += batch_n

        test_metrics = evaluate_epoch(
            model=model,
            loader=test_loader,
            beta=spec.beta,
            device=target_device,
            deterministic=True,
        )
        elapsed = time.perf_counter() - t0
        denom = max(1, train_samples)

        row = {
            "model_name": spec.name,
            "display_name": spec.display_name,
            "latent_dim": spec.latent_dim,
            "target_beta": float(spec.beta),
            "effective_beta": float(eff_beta),
            "epoch": epoch,
            "train_total_loss": sum_train_total / denom,
            "train_bce": sum_train_bce / denom,
            "train_kl": sum_train_kl / denom,
            "test_total_loss": test_metrics["total_loss"],
            "test_bce": test_metrics["bce"],
            "test_kl": test_metrics["kl"],
            "epoch_seconds": elapsed,
        }
        records.append(row)

        if verbose:
            print(
                f"[{spec.name}] Epoch {epoch:02d}/{spec.epochs:02d} "
                f"| train BCE={row['train_bce']:.2f} KL={row['train_kl']:.2f} "
                f"| test BCE={row['test_bce']:.2f} KL={row['test_kl']:.2f} "
                f"({elapsed:.1f}s)",
                flush=True,
            )

    return TrainingResult(spec=spec, model=model, history=pd.DataFrame(records))


def run_training_suite(
    specs: tuple[ModelSpec, ...] = MODEL_SPECS,
    data_dir: Path | str = DATA_DIR,
    batch_size: int = BATCH_SIZE,
    lr: float = LEARNING_RATE,
    seed: int = SEED,
    device: torch.device | None = None,
    verbose: bool = True,
) -> dict[str, TrainingResult]:
    """Train all configured benchmark models deterministically on Fashion-MNIST."""
    train_loader, test_loader = load_fashion_mnist(
        data_dir=data_dir,
        batch_size=batch_size,
        seed=seed,
    )
    results: dict[str, TrainingResult] = {}
    for spec in specs:
        results[spec.name] = train_vae(
            spec=spec,
            train_loader=train_loader,
            test_loader=test_loader,
            lr=lr,
            seed=seed,
            device=device,
            verbose=verbose,
        )
    return results
