"""MWM v2.1 — Feature vector assembly from upstream components.

Assembles the ~162-dim feature vector consumed by the 5 LightGBM decision heads.
Zero hand-crafted trading features. Every dimension comes from the world model
state or divergence signals.

Feature layout (v1):
    h_projected        : 64  dims  — h_t projected via frozen PCA
    z_top_k_probs      : 64  dims  — top-2 softmax probs per z category (32 * 2)
    surprise_magnitude : 1   dim
    surprise_pca       : 12  dims  — PCA projection of surprise_z
    surprise_clusters  : 10  dims  — soft cluster assignment probs
    surprise_persist   : 3   dims  — rolling mean at 3 windows
    surprise_accel     : 1   dim   — slope of magnitude trend
    surprise_novelty   : 1   dim   — Mahalanobis distance
    probe_surprises    : 6   dims  — deviation norm per interpretable probe
    context_c          : 0   dims  — zeros in v1 (placeholder removed)
    -------------------------------------------------------
    Total              : 162 dims
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class FeatureConfig:
    """Configuration for feature assembly.

    Attributes:
        h_dim: Dimension of deterministic state h_t from world model.
        h_projection_dim: Target dimension after PCA projection of h_t.
        z_categories: Number of categorical groups in z_t.
        z_classes: Number of classes per category in z_t.
        z_top_k: Number of top class probabilities to retain per category.
        n_pca_components: Number of PCA components for surprise decomposition.
        n_clusters: Number of surprise clusters.
        n_persistence_windows: Number of rolling persistence windows.
        n_probes: Number of interpretable probes (Channel B).
        context_dim: Dimension of context vector c (0 in v1).
    """

    h_dim: int = 256
    h_projection_dim: int = 64
    z_categories: int = 32
    z_classes: int = 32
    z_top_k: int = 2
    n_pca_components: int = 12
    n_clusters: int = 10
    n_persistence_windows: int = 3
    n_probes: int = 6
    context_dim: int = 0

    @property
    def expected_dim(self) -> int:
        """Total expected feature dimension."""
        return (
            self.h_projection_dim
            + self.z_categories * self.z_top_k
            + 1  # surprise_magnitude
            + self.n_pca_components
            + self.n_clusters
            + self.n_persistence_windows
            + 1  # surprise_acceleration
            + 1  # surprise_novelty
            + self.n_probes
            + self.context_dim
        )


class FeatureAssembler:
    """Assembles the flat feature vector for LightGBM from upstream components.

    Takes world model state, Channel A divergence signals, and Channel B probe
    divergence signals. Produces a flat numpy array with named features.

    CRITICAL: Zero hand-crafted trading features. If you find yourself computing
    RSI, MACD, or any traditional indicator, STOP.

    Args:
        config: FeatureConfig with dimensionality specifications.
        h_projection_matrix: Frozen PCA components for projecting h_t,
            shape (h_projection_dim, h_dim). If None, uses identity slice.
    """

    def __init__(
        self,
        config: Optional[FeatureConfig] = None,
        h_projection_matrix: Optional[np.ndarray] = None,
    ) -> None:
        self.config = config or FeatureConfig()
        cfg = self.config

        if h_projection_matrix is not None:
            if h_projection_matrix.shape != (cfg.h_projection_dim, cfg.h_dim):
                raise ValueError(
                    f"h_projection_matrix shape {h_projection_matrix.shape} "
                    f"does not match config ({cfg.h_projection_dim}, {cfg.h_dim})"
                )
            self._h_proj = np.ascontiguousarray(
                h_projection_matrix, dtype=np.float64
            )
        else:
            # Default: take first h_projection_dim dims (identity slice)
            self._h_proj = None

        self._feature_names: Optional[List[str]] = None

    @property
    def feature_names(self) -> List[str]:
        """Ordered list of feature names for LightGBM."""
        if self._feature_names is not None:
            return self._feature_names

        cfg = self.config
        names: List[str] = []

        # h_t projected
        for i in range(cfg.h_projection_dim):
            names.append(f"h_proj_{i}")

        # z_t top-k probs
        for cat in range(cfg.z_categories):
            for k in range(cfg.z_top_k):
                names.append(f"z_cat{cat}_top{k}_prob")

        # Surprise magnitude
        names.append("surprise_magnitude")

        # Surprise PCA
        for i in range(cfg.n_pca_components):
            names.append(f"surprise_pca_{i}")

        # Surprise cluster probs
        for i in range(cfg.n_clusters):
            names.append(f"surprise_cluster_{i}")

        # Surprise persistence
        for i in range(cfg.n_persistence_windows):
            names.append(f"surprise_persist_{i}")

        # Surprise acceleration
        names.append("surprise_acceleration")

        # Surprise novelty
        names.append("surprise_novelty")

        # Probe surprises
        probe_names = [
            "spread", "depth", "flow", "volatility", "imbalance", "cancel_rate"
        ]
        for pname in probe_names[: cfg.n_probes]:
            names.append(f"probe_{pname}_surprise")

        # Context (v1: empty)
        for i in range(cfg.context_dim):
            names.append(f"context_{i}")

        self._feature_names = names
        return self._feature_names

    @property
    def feature_dim(self) -> int:
        """Total feature dimension."""
        return len(self.feature_names)

    def assemble(
        self,
        h_t: np.ndarray,
        z_t: np.ndarray,
        surprise_magnitude: float,
        surprise_pca: np.ndarray,
        surprise_cluster_probs: np.ndarray,
        surprise_persistence: np.ndarray,
        surprise_acceleration: float,
        surprise_novelty: float,
        probe_surprises: np.ndarray,
        context: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Assemble a single feature vector from upstream outputs.

        Args:
            h_t: Deterministic state from world model, shape (h_dim,).
            z_t: Stochastic categorical latent, shape (z_categories, z_classes).
                Raw logits or probabilities; softmax is applied internally.
            surprise_magnitude: L2 norm of surprise_z (scalar).
            surprise_pca: PCA projection of surprise, shape (n_pca_components,).
            surprise_cluster_probs: Cluster assignment probs, shape (n_clusters,).
            surprise_persistence: Rolling mean at each window, shape (n_windows,).
            surprise_acceleration: Slope of magnitude trend (scalar).
            surprise_novelty: Mahalanobis distance (scalar).
            probe_surprises: Deviation norms from Channel B, shape (n_probes,).
            context: Optional context vector, shape (context_dim,). Zeros in v1.

        Returns:
            Flat feature vector, shape (feature_dim,).

        Raises:
            ValueError: If any input dimension does not match config.
        """
        cfg = self.config

        # --- Validate inputs ---
        self._validate_inputs(
            h_t, z_t, surprise_pca, surprise_cluster_probs,
            surprise_persistence, probe_surprises, context,
        )

        parts: List[np.ndarray] = []

        # 1. Project h_t to lower dim
        if self._h_proj is not None:
            h_projected = self._h_proj @ h_t.astype(np.float64)
        else:
            h_projected = h_t[:cfg.h_projection_dim].astype(np.float64)
        parts.append(h_projected)

        # 2. z_t top-k probabilities per category
        z_probs = _softmax_2d(z_t.astype(np.float64))  # (z_cat, z_cls)
        z_topk = _extract_top_k_probs(z_probs, cfg.z_top_k)  # (z_cat * z_top_k,)
        parts.append(z_topk)

        # 3. Surprise magnitude
        parts.append(np.array([surprise_magnitude], dtype=np.float64))

        # 4. Surprise PCA
        parts.append(surprise_pca.astype(np.float64))

        # 5. Surprise cluster probs
        parts.append(surprise_cluster_probs.astype(np.float64))

        # 6. Surprise persistence (replace NaN with 0 for cold-start)
        persist = np.nan_to_num(
            surprise_persistence.astype(np.float64), nan=0.0
        )
        parts.append(persist)

        # 7. Surprise acceleration (replace NaN with 0)
        accel = 0.0 if np.isnan(surprise_acceleration) else surprise_acceleration
        parts.append(np.array([accel], dtype=np.float64))

        # 8. Surprise novelty
        parts.append(np.array([surprise_novelty], dtype=np.float64))

        # 9. Probe surprises
        parts.append(probe_surprises.astype(np.float64))

        # 10. Context (zeros in v1)
        if cfg.context_dim > 0:
            if context is not None:
                parts.append(context.astype(np.float64))
            else:
                parts.append(np.zeros(cfg.context_dim, dtype=np.float64))

        feature_vec = np.concatenate(parts)

        # Final dim check
        expected = cfg.expected_dim
        if feature_vec.shape[0] != expected:
            raise ValueError(
                f"Assembled feature dim {feature_vec.shape[0]} != "
                f"expected {expected}"
            )

        return feature_vec

    def assemble_batch(
        self,
        h_t_batch: np.ndarray,
        z_t_batch: np.ndarray,
        surprise_magnitude_batch: np.ndarray,
        surprise_pca_batch: np.ndarray,
        surprise_cluster_probs_batch: np.ndarray,
        surprise_persistence_batch: np.ndarray,
        surprise_acceleration_batch: np.ndarray,
        surprise_novelty_batch: np.ndarray,
        probe_surprises_batch: np.ndarray,
        context_batch: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Assemble feature matrix for a batch of samples.

        All inputs have leading batch dimension N.

        Args:
            h_t_batch: (N, h_dim)
            z_t_batch: (N, z_categories, z_classes)
            surprise_magnitude_batch: (N,)
            surprise_pca_batch: (N, n_pca_components)
            surprise_cluster_probs_batch: (N, n_clusters)
            surprise_persistence_batch: (N, n_persistence_windows)
            surprise_acceleration_batch: (N,)
            surprise_novelty_batch: (N,)
            probe_surprises_batch: (N, n_probes)
            context_batch: Optional (N, context_dim)

        Returns:
            Feature matrix, shape (N, feature_dim).
        """
        cfg = self.config
        n = h_t_batch.shape[0]

        parts: List[np.ndarray] = []

        # 1. Project h_t batch
        h_batch = h_t_batch.astype(np.float64)
        if self._h_proj is not None:
            h_projected = h_batch @ self._h_proj.T  # (N, h_proj_dim)
        else:
            h_projected = h_batch[:, :cfg.h_projection_dim]
        parts.append(h_projected)

        # 2. z_t top-k probs batch
        z_batch = z_t_batch.astype(np.float64)
        z_probs = _softmax_3d(z_batch)  # (N, z_cat, z_cls)
        z_topk_list = []
        for i in range(n):
            z_topk_list.append(_extract_top_k_probs(z_probs[i], cfg.z_top_k))
        parts.append(np.array(z_topk_list))  # (N, z_cat * z_top_k)

        # 3. Surprise magnitude
        parts.append(surprise_magnitude_batch[:, None].astype(np.float64))

        # 4. Surprise PCA
        parts.append(surprise_pca_batch.astype(np.float64))

        # 5. Surprise cluster probs
        parts.append(surprise_cluster_probs_batch.astype(np.float64))

        # 6. Surprise persistence
        persist = np.nan_to_num(
            surprise_persistence_batch.astype(np.float64), nan=0.0
        )
        parts.append(persist)

        # 7. Surprise acceleration
        accel = np.nan_to_num(
            surprise_acceleration_batch[:, None].astype(np.float64), nan=0.0
        )
        parts.append(accel)

        # 8. Surprise novelty
        parts.append(surprise_novelty_batch[:, None].astype(np.float64))

        # 9. Probe surprises
        parts.append(probe_surprises_batch.astype(np.float64))

        # 10. Context
        if cfg.context_dim > 0:
            if context_batch is not None:
                parts.append(context_batch.astype(np.float64))
            else:
                parts.append(np.zeros((n, cfg.context_dim), dtype=np.float64))

        features = np.hstack(parts)

        expected = cfg.expected_dim
        if features.shape[1] != expected:
            raise ValueError(
                f"Batch feature dim {features.shape[1]} != expected {expected}"
            )

        return features

    def _validate_inputs(
        self,
        h_t: np.ndarray,
        z_t: np.ndarray,
        surprise_pca: np.ndarray,
        surprise_cluster_probs: np.ndarray,
        surprise_persistence: np.ndarray,
        probe_surprises: np.ndarray,
        context: Optional[np.ndarray],
    ) -> None:
        """Validate input dimensions against config."""
        cfg = self.config

        if h_t.shape != (cfg.h_dim,):
            raise ValueError(
                f"h_t shape {h_t.shape} != expected ({cfg.h_dim},)"
            )
        if z_t.shape != (cfg.z_categories, cfg.z_classes):
            raise ValueError(
                f"z_t shape {z_t.shape} != expected "
                f"({cfg.z_categories}, {cfg.z_classes})"
            )
        if surprise_pca.shape != (cfg.n_pca_components,):
            raise ValueError(
                f"surprise_pca shape {surprise_pca.shape} != "
                f"expected ({cfg.n_pca_components},)"
            )
        if surprise_cluster_probs.shape != (cfg.n_clusters,):
            raise ValueError(
                f"surprise_cluster_probs shape {surprise_cluster_probs.shape} "
                f"!= expected ({cfg.n_clusters},)"
            )
        if surprise_persistence.shape != (cfg.n_persistence_windows,):
            raise ValueError(
                f"surprise_persistence shape {surprise_persistence.shape} "
                f"!= expected ({cfg.n_persistence_windows},)"
            )
        if probe_surprises.shape != (cfg.n_probes,):
            raise ValueError(
                f"probe_surprises shape {probe_surprises.shape} != "
                f"expected ({cfg.n_probes},)"
            )
        if context is not None and cfg.context_dim > 0:
            if context.shape != (cfg.context_dim,):
                raise ValueError(
                    f"context shape {context.shape} != "
                    f"expected ({cfg.context_dim},)"
                )


# ===================================================================
# Utility functions
# ===================================================================


def _softmax_2d(logits: np.ndarray) -> np.ndarray:
    """Row-wise softmax for 2D array (z_categories, z_classes).

    Args:
        logits: (C, K) raw logits.

    Returns:
        (C, K) probabilities, each row sums to 1.
    """
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exp_val = np.exp(shifted)
    return exp_val / np.sum(exp_val, axis=-1, keepdims=True)


def _softmax_3d(logits: np.ndarray) -> np.ndarray:
    """Batch row-wise softmax for 3D array (N, z_categories, z_classes).

    Args:
        logits: (N, C, K) raw logits.

    Returns:
        (N, C, K) probabilities.
    """
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exp_val = np.exp(shifted)
    return exp_val / np.sum(exp_val, axis=-1, keepdims=True)


def _extract_top_k_probs(probs: np.ndarray, k: int) -> np.ndarray:
    """Extract top-k probabilities per category and flatten.

    Args:
        probs: (z_categories, z_classes) probability matrix.
        k: Number of top probabilities to retain per category.

    Returns:
        (z_categories * k,) flat array of top-k probs in descending order.
    """
    # Sort descending along class dimension, take top-k
    sorted_probs = np.sort(probs, axis=-1)[:, ::-1]  # (C, K) descending
    top_k = sorted_probs[:, :k]  # (C, k)
    return top_k.ravel()
