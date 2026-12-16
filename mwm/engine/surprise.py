"""MWM v2.1 — Surprise PCA/clustering decomposition.

Fits PCA and K-means on validation surprise vectors to produce frozen
decomposition artifacts (PCA components, cluster centers, baseline
covariance). These are computed once from Phase 1b validation data
and frozen forever.

This module uses sklearn for fitting (offline only). The resulting
artifacts are plain numpy arrays consumed by the DivergenceEngine
at inference with zero sklearn dependency.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class DecompositionArtifacts:
    """Frozen artifacts from surprise decomposition.

    These are saved to disk after fitting and loaded by the DivergenceEngine.

    Attributes:
        pca_components: PCA components, shape (K, d).
        pca_explained_variance_ratio: Variance explained by each component, shape (K,).
        pca_mean: Mean used for centering during PCA fit, shape (d,).
        cluster_centers: K-means cluster centers, shape (n_clusters, d).
        baseline_mean: Mean of the surprise distribution, shape (d,).
        baseline_cov: Covariance of the surprise distribution, shape (d, d).
        baseline_cov_inv: Inverse covariance, shape (d, d).
    """

    pca_components: np.ndarray
    pca_explained_variance_ratio: np.ndarray
    pca_mean: np.ndarray
    cluster_centers: np.ndarray
    baseline_mean: np.ndarray
    baseline_cov: np.ndarray
    baseline_cov_inv: np.ndarray


class SurpriseDecomposer:
    """PCA + clustering decomposition of surprise vectors.

    Fits on validation surprise vectors. Produces frozen artifacts for
    the DivergenceEngine.

    Args:
        n_components: Number of PCA components to retain. If None, auto-select
            based on min_variance_explained.
        min_variance_explained: Minimum cumulative variance explained. Used
            for auto-selecting n_components when n_components is None.
        n_clusters: Number of K-means clusters (surprise archetypes).
        random_state: Random seed for reproducibility.
        cov_reg: Regularization added to diagonal of covariance matrix
            before inversion (numerical stability).
    """

    def __init__(
        self,
        n_components: Optional[int] = 12,
        min_variance_explained: float = 0.90,
        n_clusters: int = 10,
        random_state: int = 42,
        cov_reg: float = 1e-6,
    ) -> None:
        self._n_components = n_components
        self._min_variance_explained = min_variance_explained
        self._n_clusters = n_clusters
        self._random_state = random_state
        self._cov_reg = cov_reg
        self._artifacts: Optional[DecompositionArtifacts] = None

    @property
    def artifacts(self) -> DecompositionArtifacts:
        """Access fitted artifacts. Raises if not yet fitted."""
        if self._artifacts is None:
            raise RuntimeError("SurpriseDecomposer has not been fitted yet")
        return self._artifacts

    def fit(self, surprise_vectors: np.ndarray) -> DecompositionArtifacts:
        """Fit PCA and K-means on validation surprise vectors.

        Args:
            surprise_vectors: Shape (N, d) where N is the number of validation
                samples and d is the representation dimension.

        Returns:
            DecompositionArtifacts with all frozen components.
        """
        n_samples, d = surprise_vectors.shape
        logger.info(
            "Fitting surprise decomposition on %d vectors of dim %d", n_samples, d
        )

        # --- PCA ---
        pca_components, explained_ratio, pca_mean = self._fit_pca(surprise_vectors)

        # --- K-means ---
        cluster_centers = self._fit_kmeans(surprise_vectors)

        # --- Baseline statistics for Mahalanobis ---
        baseline_mean = np.mean(surprise_vectors, axis=0)
        baseline_cov = np.cov(surprise_vectors, rowvar=False)
        # Regularize before inversion
        baseline_cov_reg = baseline_cov + self._cov_reg * np.eye(d)
        baseline_cov_inv = np.linalg.inv(baseline_cov_reg)

        self._artifacts = DecompositionArtifacts(
            pca_components=pca_components,
            pca_explained_variance_ratio=explained_ratio,
            pca_mean=pca_mean,
            cluster_centers=cluster_centers,
            baseline_mean=baseline_mean,
            baseline_cov=baseline_cov,
            baseline_cov_inv=baseline_cov_inv,
        )

        logger.info(
            "Surprise decomposition fitted: %d PCA components (%.1f%% variance), "
            "%d clusters",
            pca_components.shape[0],
            100.0 * np.sum(explained_ratio),
            cluster_centers.shape[0],
        )
        return self._artifacts

    def _fit_pca(
        self, data: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Fit PCA using numpy SVD (no sklearn dependency).

        Returns:
            (components (K, d), explained_variance_ratio (K,), mean (d,))
        """
        mean = np.mean(data, axis=0)
        centered = data - mean
        n = data.shape[0]

        # Economy SVD
        U, S, Vt = np.linalg.svd(centered, full_matrices=False)

        # Explained variance
        explained_var = (S ** 2) / (n - 1)
        total_var = np.sum(explained_var)
        explained_ratio = explained_var / total_var

        # Select number of components
        if self._n_components is not None:
            k = min(self._n_components, len(S))
        else:
            cumulative = np.cumsum(explained_ratio)
            k = int(np.searchsorted(cumulative, self._min_variance_explained) + 1)
            k = min(k, len(S))

        logger.info(
            "PCA: retaining %d components explaining %.1f%% variance",
            k,
            100.0 * np.sum(explained_ratio[:k]),
        )

        return Vt[:k], explained_ratio[:k], mean

    def _fit_kmeans(self, data: np.ndarray) -> np.ndarray:
        """Fit K-means using Lloyd's algorithm (pure numpy).

        Returns:
            Cluster centers of shape (n_clusters, d).
        """
        rng = np.random.RandomState(self._random_state)
        n_samples, d = data.shape
        k = min(self._n_clusters, n_samples)

        # K-means++ initialization
        centers = np.empty((k, d), dtype=np.float64)
        idx = rng.randint(n_samples)
        centers[0] = data[idx]

        for i in range(1, k):
            # Compute distances to nearest existing center
            dists = np.min(
                np.sum((data[:, None, :] - centers[None, :i, :]) ** 2, axis=2),
                axis=1,
            )
            probs = dists / np.sum(dists)
            idx = rng.choice(n_samples, p=probs)
            centers[i] = data[idx]

        # Lloyd's iterations
        max_iter = 100
        for iteration in range(max_iter):
            # Assign each point to nearest center
            # (N, 1, d) - (1, k, d) -> (N, k, d) -> (N, k)
            dists = np.sum((data[:, None, :] - centers[None, :, :]) ** 2, axis=2)
            assignments = np.argmin(dists, axis=1)

            # Update centers
            new_centers = np.empty_like(centers)
            for j in range(k):
                mask = assignments == j
                if np.any(mask):
                    new_centers[j] = np.mean(data[mask], axis=0)
                else:
                    # Re-initialize empty cluster from random point
                    new_centers[j] = data[rng.randint(n_samples)]

            # Check convergence
            shift = np.max(np.linalg.norm(new_centers - centers, axis=1))
            centers = new_centers
            if shift < 1e-6:
                logger.info("K-means converged at iteration %d", iteration + 1)
                break

        return centers

    def save(self, path: str | Path) -> None:
        """Save frozen artifacts to disk as numpy .npz.

        Args:
            path: File path for the .npz file.
        """
        artifacts = self.artifacts  # raises if not fitted
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        np.savez(
            path,
            pca_components=artifacts.pca_components,
            pca_explained_variance_ratio=artifacts.pca_explained_variance_ratio,
            pca_mean=artifacts.pca_mean,
            cluster_centers=artifacts.cluster_centers,
            baseline_mean=artifacts.baseline_mean,
            baseline_cov=artifacts.baseline_cov,
            baseline_cov_inv=artifacts.baseline_cov_inv,
        )
        logger.info("Saved surprise decomposition artifacts to %s", path)

    @classmethod
    def load(cls, path: str | Path) -> "SurpriseDecomposer":
        """Load frozen artifacts from disk.

        Args:
            path: File path to the .npz file.

        Returns:
            SurpriseDecomposer instance with loaded artifacts.
        """
        data = np.load(path)
        decomposer = cls()
        decomposer._artifacts = DecompositionArtifacts(
            pca_components=data["pca_components"],
            pca_explained_variance_ratio=data["pca_explained_variance_ratio"],
            pca_mean=data["pca_mean"],
            cluster_centers=data["cluster_centers"],
            baseline_mean=data["baseline_mean"],
            baseline_cov=data["baseline_cov"],
            baseline_cov_inv=data["baseline_cov_inv"],
        )
        logger.info(
            "Loaded surprise decomposition: %d PCA components, %d clusters from %s",
            decomposer._artifacts.pca_components.shape[0],
            decomposer._artifacts.cluster_centers.shape[0],
            path,
        )
        return decomposer
