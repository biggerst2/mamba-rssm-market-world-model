#!/usr/bin/env python3
"""Build package-consistent decision features from frozen artifacts.

This script uses the packaged world model, divergence engine, probe bank, and
feature assembler so offline feature generation matches the runtime path.
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path

import numpy as np
import torch

from mwm.data.rt_sequences import load_split_dates
from mwm.decision.features import FeatureAssembler, FeatureConfig
from mwm.engine.divergence import DivergenceEngine
from mwm.engine.probes import ProbeBank
from mwm.engine.signals import SignalAggregator
from mwm.models.world_model import MambaRSSM, WorldModelState

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

WORLD_MODEL_DIR = Path("mwm/artifacts/world_model")
RT_DIR = Path("mwm/data/r_t_sequences/500ms")
SPLIT_DIR = Path("mwm/data/processed")
ENGINE_DIR = Path("mwm/artifacts/engine")
PROBE_WEIGHTS = Path("mwm/artifacts/probes/probe_weights.npz")
OUTPUT_DIR = Path("mwm/data/features")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

N_CONTEXT = 32
STRIDE = 16
CADENCE_S = 0.5


def build_components(device: str):
    model = MambaRSSM.load_frozen(WORLD_MODEL_DIR, device=device)
    decomp = np.load(ENGINE_DIR / "surprise_decomposition.npz")
    divergence = DivergenceEngine(
        pca_components=decomp["pca_components"],
        cluster_centers=decomp["cluster_centers"],
        baseline_cov_inv=decomp["baseline_cov_inv"],
        baseline_mean=decomp["baseline_mean"],
        cluster_temperature=1.0,
    )
    probe_bank = ProbeBank.load(PROBE_WEIGHTS)

    feature_cfg = FeatureConfig(
        h_dim=model.config.h_dim,
        h_projection_dim=min(64, model.config.h_dim),
        z_categories=model.config.z_categories,
        z_classes=model.config.z_classes,
        n_pca_components=divergence.n_components,
        n_clusters=divergence.n_clusters,
        n_probes=len(probe_bank.probe_names),
    )
    assembler = FeatureAssembler(feature_cfg)
    return model, divergence, probe_bank, assembler


def process_split(
    model: MambaRSSM,
    divergence: DivergenceEngine,
    probe_bank: ProbeBank,
    assembler: FeatureAssembler,
    dates: list[str],
    rt_dir: Path,
    device: str,
    split_name: str,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Process a split into a feature matrix and aligned timestamps."""
    model.eval()
    all_features = []
    all_timestamps = []

    for date_str in sorted(dates):
        rt_path = rt_dir / f"{date_str}_rt.npz"
        if not rt_path.exists():
            continue

        data = np.load(rt_path)
        raw_rt = data["r_t"]
        timestamps = data["timestamps"]
        if len(raw_rt) <= N_CONTEXT:
            continue

        signal_agg = SignalAggregator(cadence_s=CADENCE_S)
        valid_starts = list(range(0, len(raw_rt) - (N_CONTEXT + 1) + 1, STRIDE))

        for batch_start in range(0, len(valid_starts), 128):
            batch_indices = valid_starts[batch_start : batch_start + 128]
            if not batch_indices:
                continue

            seqs = [raw_rt[idx : idx + N_CONTEXT + 1] for idx in batch_indices]
            batch_np = np.stack(seqs)
            batch = torch.from_numpy(batch_np).float().to(device)

            with torch.no_grad():
                obs = model.observe_sequence(batch[:, :N_CONTEXT])
                state = WorldModelState(
                    h=obs["h_seq"][:, -1],
                    z=obs["z_seq"][:, -1],
                    logits=obs["posterior_logits"][:, -1],
                )
                pred_mean, pred_std = model.predict_r(state)

            h_batch = state.h.cpu().numpy()
            z_batch = state.z.cpu().numpy()
            pred_mean_np = pred_mean.cpu().numpy()
            pred_std_np = pred_std.cpu().numpy()
            actual_np = batch_np[:, N_CONTEXT]

            for i, start_idx in enumerate(batch_indices):
                ts_idx = start_idx + N_CONTEXT
                ts = float(timestamps[ts_idx]) if ts_idx < len(timestamps) else 0.0

                div_result = divergence.compute(
                    predicted_mean=pred_mean_np[i].astype(np.float64),
                    predicted_std=pred_std_np[i].astype(np.float64),
                    actual=actual_np[i].astype(np.float64),
                )
                probe_devs = probe_bank.compute_divergence(
                    imagined_r_t=pred_mean_np[i].astype(np.float64),
                    actual_r_t=actual_np[i].astype(np.float64),
                    timestamp=ts / 1e9 if ts > 0 else None,
                )
                probe_dev_norms = probe_bank.divergence_to_feature_vector(probe_devs)
                signal_snap = signal_agg.update(
                    surprise_magnitude=div_result.surprise_magnitude,
                    surprise_novelty=div_result.surprise_novelty,
                    surprise_pca=div_result.surprise_pca,
                    probe_deviations={
                        dev.name: dev.deviation_norm for dev in probe_devs
                    },
                    timestamp=ts / 1e9 if ts > 0 else 0.0,
                )

                feature = assembler.assemble(
                    h_t=h_batch[i],
                    z_t=z_batch[i],
                    surprise_magnitude=div_result.surprise_magnitude,
                    surprise_pca=div_result.surprise_pca,
                    surprise_cluster_probs=div_result.surprise_cluster_probs,
                    surprise_persistence=signal_snap.surprise_persistence,
                    surprise_acceleration=signal_snap.surprise_acceleration,
                    surprise_novelty=div_result.surprise_novelty,
                    probe_surprises=probe_dev_norms,
                )
                all_features.append(feature)
                all_timestamps.append(int(ts))

        logger.info(
            "  %s: %d windows -> %d cumulative features",
            date_str,
            len(valid_starts),
            len(all_features),
        )

    if all_features:
        features = np.stack(all_features)
    else:
        features = np.zeros((0, assembler.feature_dim), dtype=np.float64)
    timestamps_arr = np.asarray(all_timestamps, dtype=np.int64)
    logger.info("%s: %d samples, %d features", split_name, len(features), features.shape[1])
    return features, timestamps_arr, assembler.feature_names


def main() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, divergence, probe_bank, assembler = build_components(device)

    logger.info(
        "Loaded world model: h_dim=%d, z=%dx%d, feature_dim=%d",
        model.config.h_dim,
        model.config.z_categories,
        model.config.z_classes,
        assembler.feature_dim,
    )

    splits = {
        name: load_split_dates(SPLIT_DIR, name)
        for name in ("train", "val", "test")
    }
    for name, dates in splits.items():
        logger.info("%s: %d dates", name, len(dates))

    metadata = {
        "world_model_source": str(WORLD_MODEL_DIR),
        "divergence_source": str(ENGINE_DIR / "surprise_decomposition.npz"),
        "probe_source": str(PROBE_WEIGHTS),
        "feature_dim": assembler.feature_dim,
        "n_context": N_CONTEXT,
        "stride": STRIDE,
        "cadence_s": CADENCE_S,
    }

    for split_name in ("val", "train", "test"):
        logger.info("\n=== Processing %s ===", split_name)
        t0 = time.time()
        features, timestamps, feature_names = process_split(
            model,
            divergence,
            probe_bank,
            assembler,
            splits[split_name],
            RT_DIR,
            device,
            split_name=split_name,
        )
        out_path = OUTPUT_DIR / f"{split_name}_features.npz"
        np.savez_compressed(
            out_path,
            features=features,
            timestamps=timestamps,
            feature_names=np.asarray(feature_names, dtype=object),
        )
        logger.info("Saved %s in %.1fs -> %s", split_name, time.time() - t0, out_path)

    with open(OUTPUT_DIR / "feature_metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)
    logger.info("Saved metadata -> %s", OUTPUT_DIR / "feature_metadata.json")


if __name__ == "__main__":
    main()
