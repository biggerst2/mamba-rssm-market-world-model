"""MWM v2.1 — Channel A: Native divergence in learned representation space.

Computes the full native divergence pipeline:

    1. surprise_raw = actual - predicted_mean
    2. surprise_z = surprise_raw / predicted_std  (per-dimension z-score)
    3. surprise_pca = project surprise_z onto frozen PCA components
    4. surprise_cluster_probs = soft assignment to frozen cluster centers
    5. surprise_novelty = Mahalanobis distance from frozen baseline

All operations are pure numpy. Zero trainable parameters.
Performance target: <1ms per call on CPU.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional

import numpy as np

# Minimum epsilon for numerical stability when dividing by predicted_std.
_STD_EPS = 1e-8


@dataclass
class DivergenceResult:
    """Complete Channel A divergence output for one timestep.

    Attributes:
        surprise_raw: Raw difference (actual - predicted_mean) in R^d.
        surprise_z: Per-dimension z-score (surprise_raw / predicted_std) in R^d.
        surprise_magnitude: L2 norm of surprise_z (scalar).
        surprise_pca: Surprise projected onto frozen PCA components in R^K.
        surprise_cluster_probs: Soft assignment to frozen cluster centers in R^n_clusters.
        surprise_novelty: Mahalanobis distance from frozen baseline (scalar).
    """

    surprise_raw: np.ndarray
    surprise_z: np.ndarray
    surprise_magnitude: float
    surprise_pca: np.ndarray
    surprise_cluster_probs: np.ndarray
    surprise_novelty: float

    def to_feature_vector(self) -> np.ndarray:
        """Flatten all Channel A signals into a single feature vector.

        Layout: [magnitude(1), pca(K), cluster_probs(C), novelty(1)]

        Returns:
            1-D numpy array of shape (1 + K + C + 1,).
        """
        return np.concatenate([
            np.array([self.surprise_magnitude]),
            self.surprise_pca,
            self.surprise_cluster_probs,
            np.array([self.surprise_novelty]),
        ])


class DivergenceEngine:
    """Mechanical divergence computation engine with zero trainable parameters.

    Accepts frozen PCA components, cluster centers, and baseline covariance
    at construction. All computation is pure numpy.

    Args:
        pca_components: Frozen PCA components of shape (K, d) where K is the
            number of retained components and d is the representation dim.
        cluster_centers: Frozen cluster centers of shape (n_clusters, d).
        baseline_cov_inv: Inverse of the frozen baseline covariance matrix,
            shape (d, d). Used for Mahalanobis distance computation.
        baseline_mean: Mean of the training surprise distribution, shape (d,).
            Used as the reference point for Mahalanobis distance.
        cluster_temperature: Temperature for soft cluster assignment. Lower
            values produce sharper assignments. Default 1.0.
    """

    def __init__(
        self,
        pca_components: np.ndarray,
        cluster_centers: np.ndarray,
        baseline_cov_inv: np.ndarray,
        baseline_mean: Optional[np.ndarray] = None,
        cluster_temperature: float = 1.0,
    ) -> None:
        # Validate inputs
        if pca_components.ndim != 2:
            raise ValueError(
                f"pca_components must be 2-D (K, d), got shape {pca_components.shape}"
            )
        if cluster_centers.ndim != 2:
            raise ValueError(
                f"cluster_centers must be 2-D (n_clusters, d), got shape {cluster_centers.shape}"
            )
        if baseline_cov_inv.ndim != 2:
            raise ValueError(
                f"baseline_cov_inv must be 2-D (d, d), got shape {baseline_cov_inv.shape}"
            )

        self._pca_components = np.ascontiguousarray(pca_components, dtype=np.float64)
        self._cluster_centers = np.ascontiguousarray(cluster_centers, dtype=np.float64)
        self._baseline_cov_inv = np.ascontiguousarray(baseline_cov_inv, dtype=np.float64)
        self._baseline_mean = (
            np.zeros(pca_components.shape[1], dtype=np.float64)
            if baseline_mean is None
            else np.ascontiguousarray(baseline_mean, dtype=np.float64)
        )
        self._cluster_temp = float(cluster_temperature)

        # Precompute for cluster soft assignment: squared norms of cluster centers
        # for efficient distance computation.
        self._cluster_sq_norms = np.sum(
            self._cluster_centers ** 2, axis=1
        )  # (n_clusters,)

        self._n_components = pca_components.shape[0]
        self._n_clusters = cluster_centers.shape[0]
        self._repr_dim = pca_components.shape[1]

    @property
    def n_components(self) -> int:
        """Number of PCA components."""
        return self._n_components

    @property
    def n_clusters(self) -> int:
        """Number of surprise clusters."""
        return self._n_clusters

    @property
    def repr_dim(self) -> int:
        """Representation dimensionality."""
        return self._repr_dim

    def compute(
        self,
        predicted_mean: np.ndarray,
        predicted_std: np.ndarray,
        actual: np.ndarray,
    ) -> DivergenceResult:
        """Compute full Channel A divergence for one timestep.

        Args:
            predicted_mean: World model predicted mean, shape (d,).
            predicted_std: World model predicted std, shape (d,).
                Values near zero are clipped to _STD_EPS for stability.
            actual: Actual perception representation r_t, shape (d,).

        Returns:
            DivergenceResult with all Channel A signals.

        Raises:
            ValueError: If any input contains NaN.
        """
        # --- Input validation ---
        if np.any(np.isnan(predicted_mean)) or np.any(np.isnan(predicted_std)):
            raise ValueError("predicted_mean or predicted_std contains NaN")
        if np.any(np.isnan(actual)):
            raise ValueError("actual contains NaN")

        # --- 1. Raw surprise ---
        surprise_raw = actual - predicted_mean

        # --- 2. Z-score normalization ---
        safe_std = np.maximum(predicted_std, _STD_EPS)
        surprise_z = surprise_raw / safe_std

        # --- 3. Magnitude ---
        surprise_magnitude = float(np.linalg.norm(surprise_z))

        # --- 4. PCA projection ---
        surprise_pca = self._project_pca(surprise_z)

        # --- 5. Cluster soft assignment ---
        surprise_cluster_probs = self._soft_cluster_assignment(surprise_z)

        # --- 6. Mahalanobis novelty ---
        surprise_novelty = self._mahalanobis_distance(surprise_z)

        return DivergenceResult(
            surprise_raw=surprise_raw,
            surprise_z=surprise_z,
            surprise_magnitude=surprise_magnitude,
            surprise_pca=surprise_pca,
            surprise_cluster_probs=surprise_cluster_probs,
            surprise_novelty=surprise_novelty,
        )

    def compute_batch(
        self,
        predicted_mean: np.ndarray,
        predicted_std: np.ndarray,
        actual: np.ndarray,
    ) -> list[DivergenceResult]:
        """Compute Channel A divergence for a batch of timesteps.

        Args:
            predicted_mean: Shape (N, d).
            predicted_std: Shape (N, d).
            actual: Shape (N, d).

        Returns:
            List of N DivergenceResult objects.
        """
        n = predicted_mean.shape[0]
        return [
            self.compute(predicted_mean[i], predicted_std[i], actual[i])
            for i in range(n)
        ]

    def _project_pca(self, surprise_z: np.ndarray) -> np.ndarray:
        """Project surprise_z onto frozen PCA components.

        Args:
            surprise_z: Shape (d,).

        Returns:
            Shape (K,) projection onto PCA components.
        """
        # (K, d) @ (d,) -> (K,)
        return self._pca_components @ surprise_z

    def _soft_cluster_assignment(self, surprise_z: np.ndarray) -> np.ndarray:
        """Compute soft assignment probabilities to frozen cluster centers.

        Uses negative squared Euclidean distance with temperature scaling,
        passed through softmax.

        Args:
            surprise_z: Shape (d,).

        Returns:
            Shape (n_clusters,) probability vector summing to 1.
        """
        # Squared distances: ||x - c_i||^2 = ||x||^2 - 2 * x @ c_i + ||c_i||^2
        x_sq = np.dot(surprise_z, surprise_z)
        cross = self._cluster_centers @ surprise_z  # (n_clusters,)
        sq_dists = x_sq - 2.0 * cross + self._cluster_sq_norms  # (n_clusters,)

        # Softmax of negative distances (scaled by temperature)
        logits = -sq_dists / (2.0 * self._cluster_temp)
        # Numerically stable softmax
        logits_shifted = logits - np.max(logits)
        exp_logits = np.exp(logits_shifted)
        probs = exp_logits / np.sum(exp_logits)
        return probs

    def _mahalanobis_distance(self, surprise_z: np.ndarray) -> float:
        """Compute Mahalanobis distance from frozen baseline distribution.

        d_M(x) = sqrt((x - mu)^T @ Sigma^{-1} @ (x - mu))

        Args:
            surprise_z: Shape (d,).

        Returns:
            Scalar Mahalanobis distance.
        """
        delta = surprise_z - self._baseline_mean
        # (d,) @ (d, d) @ (d,) -> scalar
        mahal_sq = delta @ self._baseline_cov_inv @ delta
        # Clip to avoid sqrt of tiny negatives from floating point
        return float(np.sqrt(max(mahal_sq, 0.0)))
