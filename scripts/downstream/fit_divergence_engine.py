#!/usr/bin/env python3
"""Fit the frozen divergence engine on packaged world-model artifacts.

This script intentionally depends on the package world-model API rather than
`exec()`ing one of the experimental training scripts. The artifact chain is:

    raw packaged world model -> held-out r_t sequences -> surprise vectors
    -> PCA/K-means decomposition -> frozen divergence artifacts
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path

import numpy as np
import torch

from mwm.data.rt_sequences import load_rt_sequences, load_split_dates
from mwm.engine.divergence import DivergenceEngine
from mwm.engine.probes import ProbeBank
from mwm.engine.surprise import SurpriseDecomposer
from mwm.models.world_model import MambaRSSM, WorldModelState

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

WORLD_MODEL_DIR = Path("mwm/artifacts/world_model")
RT_DIR = Path("mwm/data/r_t_sequences/500ms")
SPLIT_DIR = Path("mwm/data/processed")
ENGINE_DIR = Path("mwm/artifacts/engine")
PROBE_WEIGHTS = Path("mwm/artifacts/probes/probe_weights.npz")
RESULTS_DIR = Path("results")

ENGINE_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def load_model(device: str = "cuda") -> MambaRSSM:
    model = MambaRSSM.load_frozen(WORLD_MODEL_DIR, device=device)
    logger.info(
        "Loaded packaged world model: %d params",
        sum(p.numel() for p in model.parameters()),
    )
    return model


def collect_surprise_vectors(
    model: MambaRSSM,
    val_data: torch.Tensor,
    device: str,
    n_context: int = 32,
    batch_size: int = 64,
) -> tuple[np.ndarray, np.ndarray]:
    """Run 1-step predictions and collect raw surprise vectors."""
    model.eval()
    n_sequences = len(val_data)
    all_surprise = []
    all_pred_std = []

    for start in range(0, n_sequences, batch_size):
        end = min(start + batch_size, n_sequences)
        batch = val_data[start:end].to(device)

        with torch.no_grad():
            obs = model.observe_sequence(batch[:, :n_context])
            state = WorldModelState(
                h=obs["h_seq"][:, -1],
                z=obs["z_seq"][:, -1],
                logits=obs["posterior_logits"][:, -1],
            )
            r_pred_mean, r_pred_std = model.predict_r(state)
            r_actual = batch[:, n_context]

        surprise = (r_actual - r_pred_mean).cpu().numpy()
        std = r_pred_std.cpu().numpy()
        all_surprise.append(surprise)
        all_pred_std.append(std)

        if (start // batch_size) % 50 == 0:
            logger.info("  Processed %d/%d sequences", end, n_sequences)

    return np.concatenate(all_surprise), np.concatenate(all_pred_std)


def main() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"

    model = load_model(device)

    val_dates = load_split_dates(SPLIT_DIR, "val")
    val_data, n_val = load_rt_sequences(
        val_dates,
        RT_DIR,
        max_seq_len=64,
        r_dim=model.config.r_dim,
    )
    logger.info("Val data: %s from %d days", tuple(val_data.shape), n_val)

    logger.info("Collecting surprise vectors...")
    t0 = time.time()
    surprise_vecs, pred_stds = collect_surprise_vectors(model, val_data, device)
    logger.info(
        "Collected %d surprise vectors in %.1fs",
        len(surprise_vecs),
        time.time() - t0,
    )
    logger.info(
        "  surprise shape: %s, mean_norm: %.4f",
        surprise_vecs.shape,
        np.linalg.norm(surprise_vecs, axis=1).mean(),
    )
    logger.info("  pred_std shape: %s, mean: %.4f", pred_stds.shape, pred_stds.mean())

    logger.info("Fitting surprise PCA + K-means...")
    decomposer = SurpriseDecomposer(
        n_components=12,
        min_variance_explained=0.90,
        n_clusters=10,
        random_state=42,
        cov_reg=1e-6,
    )
    artifacts = decomposer.fit(surprise_vecs)

    logger.info(
        "PCA: %d components, variance explained: %.4f",
        len(artifacts.pca_explained_variance_ratio),
        artifacts.pca_explained_variance_ratio.sum(),
    )
    decomposer.save(ENGINE_DIR / "surprise_decomposition.npz")
    logger.info("Saved to %s", ENGINE_DIR / "surprise_decomposition.npz")

    engine = DivergenceEngine(
        pca_components=artifacts.pca_components,
        cluster_centers=artifacts.cluster_centers,
        baseline_cov_inv=artifacts.baseline_cov_inv,
        baseline_mean=artifacts.baseline_mean,
        cluster_temperature=1.0,
    )

    feature_dims = []
    for i in range(min(100, len(surprise_vecs))):
        result = engine.compute(
            predicted_mean=np.zeros(model.config.r_dim),
            predicted_std=np.maximum(pred_stds[i], 1e-8),
            actual=surprise_vecs[i],
        )
        feature_dims.append(len(result.to_feature_vector()))

    logger.info("DivergenceEngine output dim: %d", feature_dims[0])

    with torch.no_grad():
        batch = val_data[:1].to(device)
        obs = model.observe_sequence(batch[:, :32])
        state = WorldModelState(
            h=obs["h_seq"][:, -1],
            z=obs["z_seq"][:, -1],
            logits=obs["posterior_logits"][:, -1],
        )
        pred_mean, pred_std = model.predict_r(state)
        actual = batch[:, 32]

    result = engine.compute(
        predicted_mean=pred_mean[0].cpu().numpy(),
        predicted_std=pred_std[0].cpu().numpy(),
        actual=actual[0].cpu().numpy(),
    )
    logger.info("Single-step divergence test:")
    logger.info("  magnitude: %.4f", result.surprise_magnitude)
    logger.info("  PCA[0:3]: %s", np.round(result.surprise_pca[:3], 4))
    logger.info(
        "  cluster_probs top-3: %s",
        np.round(np.sort(result.surprise_cluster_probs)[-3:][::-1], 4),
    )
    logger.info("  novelty: %.4f", result.surprise_novelty)

    if PROBE_WEIGHTS.exists():
        probe_bank = ProbeBank.load(PROBE_WEIGHTS)
        pred_probes = probe_bank.predict_all(pred_mean[0].cpu().numpy())
        actual_probes = probe_bank.predict_all(actual[0].cpu().numpy())
        logger.info("Probe divergence (single sample):")
        for name in probe_bank.probe_names:
            p = pred_probes[name]
            a = actual_probes[name]
            logger.info(
                "  %s: predicted=%.4f, actual=%.4f, diff=%.4f",
                name,
                float(np.mean(p)),
                float(np.mean(a)),
                float(np.mean(a - p)),
            )

    results = {
        "n_surprise_vectors": int(len(surprise_vecs)),
        "surprise_mean_norm": float(np.linalg.norm(surprise_vecs, axis=1).mean()),
        "pca_n_components": int(engine.n_components),
        "pca_variance_explained": float(artifacts.pca_explained_variance_ratio.sum()),
        "n_clusters": int(engine.n_clusters),
        "channel_a_dim": int(feature_dims[0]),
        "pred_std_mean": float(pred_stds.mean()),
        "world_model_source": str(WORLD_MODEL_DIR),
    }
    with open(RESULTS_DIR / "divergence_engine_fit.json", "w") as f:
        json.dump(results, f, indent=2)
    logger.info("Saved summary to %s", RESULTS_DIR / "divergence_engine_fit.json")


if __name__ == "__main__":
    main()
