"""Offline training, evaluation, and compact artifact export pipeline."""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _PROJECT_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from vae_lab.analytics.diagnostics import (  # noqa: E402
    build_stratified_sample_indices,
    evaluate_model_diagnostics,
    extract_loader_arrays,
    generate_synthetic_ood_suite,
)
from vae_lab.analytics.latent_ops import compute_class_centroids  # noqa: E402
from vae_lab.config import (  # noqa: E402
    ARTIFACTS_DIR,
    BATCH_SIZE,
    DATA_DIR,
    DEFAULT_EPOCHS,
    FASHION_MNIST_CLASSES,
    LEARNING_RATE,
    MODEL_SPECS,
    PROJECTION_SAMPLE_COUNT,
    SEED,
)
from vae_lab.models.numpy_decoder import NumpyDecoder, save_decoder_bundle  # noqa: E402
from vae_lab.models.trainer import load_fashion_mnist, set_seed, train_vae  # noqa: E402


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for the offline Fashion VAE pipeline."""
    parser = argparse.ArgumentParser(
        description="Train 2D/16D Fashion-MNIST VAEs on CPU and export compact NumPy artifacts."
    )
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS, help="Training epochs.")
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE, help="Mini-batch size.")
    parser.add_argument("--lr", type=float, default=LEARNING_RATE, help="Adam learning rate.")
    parser.add_argument("--seed", type=int, default=SEED, help="Deterministic RNG seed.")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR, help="Fashion-MNIST cache dir.")
    parser.add_argument(
        "--output-dir", type=Path, default=ARTIFACTS_DIR, help="Artifacts output dir."
    )
    parser.add_argument(
        "--ood-samples-per-type",
        type=int,
        default=500,
        help="Number of synthetic OOD images generated per OOD category.",
    )
    return parser.parse_args()


def _select_showcase_indices(labels: np.ndarray) -> np.ndarray:
    """Select the first test sample index for each of the 10 Fashion-MNIST classes."""
    return np.array([int(np.where(labels == cls_id)[0][0]) for cls_id in range(10)], dtype=np.int64)


def run_pipeline(args: argparse.Namespace) -> None:
    """Execute training, diagnostics, parity verification, and artifact serialization."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    t_start = time.perf_counter()
    set_seed(args.seed)
    device = torch.device("cpu")
    output_dir: Path = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    print("Loading Fashion-MNIST dataset...")
    train_loader, test_loader = load_fashion_mnist(
        data_dir=args.data_dir,
        batch_size=args.batch_size,
        seed=args.seed,
    )
    test_images, test_labels = extract_loader_arrays(test_loader)
    stratified_idx = build_stratified_sample_indices(
        test_labels,
        total_samples=PROJECTION_SAMPLE_COUNT,
        seed=args.seed,
    )
    showcase_idx = _select_showcase_indices(test_labels)
    ood_images, ood_types = generate_synthetic_ood_suite(
        test_images,
        samples_per_type=args.ood_samples_per_type,
        seed=args.seed,
    )

    specs = tuple(replace(spec, epochs=args.epochs) for spec in MODEL_SPECS)

    history_frames: list[pd.DataFrame] = []
    projection_frames: list[pd.DataFrame] = []
    benchmark_models: dict[str, dict[str, Any]] = {}
    decoders_fp16: dict[str, dict[str, np.ndarray]] = {}
    centroids_by_model: dict[str, dict[str, Any]] = {}
    recon_gallery_payload: dict[str, np.ndarray] = {
        "showcase_originals": test_images[showcase_idx].astype(np.float32),
        "showcase_labels": test_labels[showcase_idx].astype(np.int64),
        "stratified_indices": stratified_idx.astype(np.int32),
        "stratified_images_u8": np.round(test_images[stratified_idx] * 255.0).astype(np.uint8),
        "stratified_labels": test_labels[stratified_idx].astype(np.int16),
        "ood_types": ood_types.astype(str),
    }

    # Include 4 representative OOD examples per category (16 total) for visual inspection.
    ood_gallery_indices: list[int] = []
    for cat in ("uniform_noise", "inverted_garment", "rotated_90", "checkerboard"):
        cat_idx = np.where(ood_types == cat)[0][:4]
        ood_gallery_indices.extend(int(i) for i in cat_idx)
    ood_gal_arr = np.asarray(ood_gallery_indices, dtype=np.int64)
    recon_gallery_payload["ood_gallery_images"] = ood_images[ood_gal_arr].astype(np.float32)
    recon_gallery_payload["ood_gallery_types"] = ood_types[ood_gal_arr].astype(str)

    # Probe points for verifying PyTorch <-> NumPy FP16 decoder parity.
    rng = np.random.default_rng(args.seed)
    parity_z_2d = rng.normal(0.0, 1.5, size=(256, 2)).astype(np.float32)

    for spec in specs:
        print(
            f"\n=== Training {spec.name} (latent_dim={spec.latent_dim}, beta={spec.beta}) ==="
        )
        result = train_vae(
            spec=spec,
            train_loader=train_loader,
            test_loader=test_loader,
            lr=args.lr,
            seed=args.seed,
            device=device,
            verbose=True,
        )
        history_frames.append(result.history)

        summary, proj_df, eval_outputs = evaluate_model_diagnostics(
            model_name=spec.name,
            display_name=spec.display_name,
            beta=spec.beta,
            model=result.model,
            test_images=test_images,
            test_labels=test_labels,
            ood_images=ood_images,
            ood_types=ood_types,
            stratified_indices=stratified_idx,
            device=device,
        )

        id_out = eval_outputs["id"]
        ood_out = eval_outputs["ood"]
        recon_gallery_payload[f"recon_{spec.name}"] = id_out["recon"][showcase_idx].astype(
            np.float32
        )
        recon_gallery_payload[f"id_neg_elbo_{spec.name}"] = id_out["neg_elbo"].astype(np.float32)
        recon_gallery_payload[f"ood_neg_elbo_{spec.name}"] = ood_out["neg_elbo"].astype(np.float32)
        recon_gallery_payload[f"ood_gallery_scores_{spec.name}"] = ood_out["neg_elbo"][
            ood_gal_arr
        ].astype(np.float32)

        if spec.name == "vae_beta1":
            # Lowest-ELBO (most prototypical ID) & highest-ELBO (most anomalous ID + OOD) gallery.
            id_order = np.argsort(id_out["neg_elbo"])
            proto_idx = id_order[:8]
            hard_id_idx = id_order[-4:][::-1]
            ood_top_idx = np.argsort(ood_out["neg_elbo"])[-4:][::-1]

            recon_gallery_payload["prototypical_images"] = test_images[proto_idx].astype(np.float32)
            recon_gallery_payload["prototypical_labels"] = test_labels[proto_idx].astype(np.int64)
            recon_gallery_payload["prototypical_scores"] = id_out["neg_elbo"][proto_idx].astype(
                np.float32
            )

            anom_imgs = np.concatenate(
                [test_images[hard_id_idx], ood_images[ood_top_idx]],
                axis=0,
            ).astype(np.float32)
            anom_scores = np.concatenate(
                [id_out["neg_elbo"][hard_id_idx], ood_out["neg_elbo"][ood_top_idx]],
                axis=0,
            ).astype(np.float32)
            anom_sources = np.array(
                [FASHION_MNIST_CLASSES[int(test_labels[i])] for i in hard_id_idx]
                + [f"OOD: {ood_types[i]}" for i in ood_top_idx],
                dtype=str,
            )
            recon_gallery_payload["anomalous_images"] = anom_imgs
            recon_gallery_payload["anomalous_scores"] = anom_scores
            recon_gallery_payload["anomalous_sources"] = anom_sources

        if spec.latent_dim == 2:
            projection_frames.append(proj_df)
            weights_fp16 = result.model.export_decoder_weights(dtype=np.float16)
            decoders_fp16[spec.name] = weights_fp16

            np_decoder = NumpyDecoder.from_weights_dict(weights_fp16)
            with torch.no_grad():
                torch_decoded = (
                    result.model.decode(torch.from_numpy(parity_z_2d)).numpy().reshape(-1, 28, 28)
                )
            np_decoded = np_decoder.decode(parity_z_2d)
            fp16_parity_err = float(np.max(np.abs(torch_decoded - np_decoded)))
            summary["fp16_decoder_max_abs_err"] = fp16_parity_err
            print(f"[{spec.name}] FP16 NumPy decoder max parity error: {fp16_parity_err:.6f}")

            centroids_by_model[spec.name] = compute_class_centroids(
                z=id_out["mu"],
                labels=test_labels,
                class_names=FASHION_MNIST_CLASSES,
            )

        benchmark_models[spec.name] = summary

    # 1. training_history.parquet
    history_df = pd.concat(history_frames, ignore_index=True)
    history_path = output_dir / "training_history.parquet"
    history_df.to_parquet(history_path, index=False)

    # 2. latent_projections.parquet
    projections_df = pd.concat(projection_frames, ignore_index=True)
    projections_path = output_dir / "latent_projections.parquet"
    projections_df.to_parquet(projections_path, index=False)

    # 3. decoders_fp16.npz
    save_decoder_bundle(decoders_fp16, output_dir / "decoders_fp16.npz")

    # 4. class_centroids.json
    centroids_path = output_dir / "class_centroids.json"
    centroids_path.write_text(json.dumps(centroids_by_model, indent=2), encoding="utf-8")

    # 5. sample_reconstructions.npz
    recon_path = output_dir / "sample_reconstructions.npz"
    np.savez_compressed(recon_path, **recon_gallery_payload)

    # 6. benchmark_summary.json
    total_runtime = time.perf_counter() - t_start
    artifact_sizes = {
        p.name: p.stat().st_size
        for p in sorted(output_dir.iterdir())
        if p.is_file()
    }
    benchmark_payload = {
        "metadata": {
            "seed": args.seed,
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "learning_rate": args.lr,
            "train_samples": 60_000,
            "test_samples": int(len(test_images)),
            "ood_samples": int(len(ood_images)),
            "ood_categories": ["uniform_noise", "inverted_garment", "rotated_90", "checkerboard"],
            "pipeline_runtime_seconds": round(total_runtime, 2),
            "total_artifact_bytes": int(sum(artifact_sizes.values())),
        },
        "models": benchmark_models,
    }
    summary_path = output_dir / "benchmark_summary.json"
    summary_path.write_text(json.dumps(benchmark_payload, indent=2), encoding="utf-8")

    total_mb = sum(artifact_sizes.values()) / (1024.0 * 1024.0)
    print("\n=== Benchmark Summary ===", flush=True)
    for name, m in benchmark_models.items():
        print(
            f"{name:10s} | params={m['param_count']:,} | BCE={m['test_bce']:.2f} "
            f"| KL={m['test_kl']:.2f} | PSNR={m['psnr_db']:.2f} dB | SSIM={m['ssim']:.3f} "
            f"| 5-NN={m['knn_purity_5']:.3f} | OOD AUC={m['ood_roc_auc']:.4f}",
            flush=True,
        )
    print(
        f"\nExported all artifacts to {output_dir} ({total_mb:.2f} MB) in {total_runtime:.1f}s.",
        flush=True,
    )


if __name__ == "__main__":
    run_pipeline(parse_args())
