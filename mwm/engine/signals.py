"""MWM v2.1 — Composite signal computation from divergence results.

Computes rolling surprise statistics: persistence, acceleration, entropy,
and composite magnitude. Uses causal ring buffers -- only past data within
the window, never future data.

All computation is pure numpy.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np

# Default persistence windows in seconds.
DEFAULT_PERSISTENCE_WINDOWS_S = [10.0, 30.0, 60.0]


@dataclass
class SignalSnapshot:
    """Complete composite signal output for one timestep.

    Attributes:
        timestamp: Timestamp of this snapshot (seconds, e.g. time.time()).
        surprise_magnitude: L2 norm of surprise_z (from DivergenceResult).
        surprise_persistence: Rolling mean of magnitude at each window.
            Shape (n_windows,). NaN if window not yet full.
        surprise_acceleration: First difference of rolling magnitude
            (linear regression slope over shortest window). NaN if not warm.
        surprise_novelty: Mahalanobis distance (from DivergenceResult).
        surprise_entropy: Shannon entropy of PCA component magnitudes.
        probe_deviations: Dict mapping probe name to deviation norm.
        is_warm: True if all persistence windows are full.
    """

    timestamp: float
    surprise_magnitude: float
    surprise_persistence: np.ndarray
    surprise_acceleration: float
    surprise_novelty: float
    surprise_entropy: float
    probe_deviations: dict
    is_warm: bool

    def to_feature_vector(self) -> np.ndarray:
        """Flatten all signals into a single feature vector.

        Layout: [magnitude(1), persistence(W), acceleration(1), novelty(1),
                 entropy(1), probe_deviations(P)]

        Returns:
            1-D numpy array.
        """
        probe_vals = np.array(list(self.probe_deviations.values()))
        return np.concatenate([
            np.array([self.surprise_magnitude]),
            self.surprise_persistence,
            np.array([self.surprise_acceleration]),
            np.array([self.surprise_novelty]),
            np.array([self.surprise_entropy]),
            probe_vals,
        ])


class SignalAggregator:
    """Stateful computation of rolling surprise statistics.

    Maintains a causal ring buffer of recent surprise magnitudes for
    computing persistence and acceleration. All rolling windows are
    strictly causal: only past data within the window.

    Args:
        persistence_windows_s: List of window durations in seconds for
            persistence computation (e.g. [10, 30, 60]).
        cadence_s: Aggregation cadence in seconds (e.g. 0.5 for 500ms).
        buffer_size: Maximum number of samples to retain. Defaults to
            enough for the largest window.
    """

    def __init__(
        self,
        persistence_windows_s: Optional[List[float]] = None,
        cadence_s: float = 0.5,
        buffer_size: Optional[int] = None,
    ) -> None:
        if persistence_windows_s is None:
            persistence_windows_s = DEFAULT_PERSISTENCE_WINDOWS_S

        self._windows_s = np.array(persistence_windows_s, dtype=np.float64)
        self._cadence_s = cadence_s

        # Window sizes in number of samples
        self._window_sizes = np.array(
            [max(1, int(round(w / cadence_s))) for w in persistence_windows_s],
            dtype=np.int64,
        )
        self._max_window = int(np.max(self._window_sizes))

        # Ring buffer
        if buffer_size is None:
            buffer_size = self._max_window + 1
        self._buffer_size = max(buffer_size, self._max_window + 1)
        self._magnitudes = np.full(self._buffer_size, np.nan, dtype=np.float64)
        self._timestamps = np.full(self._buffer_size, np.nan, dtype=np.float64)
        self._count = 0
        self._write_idx = 0

    @property
    def count(self) -> int:
        """Number of samples ingested so far."""
        return self._count

    @property
    def is_warm(self) -> bool:
        """True if all persistence windows are full."""
        return self._count >= self._max_window

    def _push(self, magnitude: float, timestamp: float) -> None:
        """Push a new magnitude into the ring buffer."""
        self._magnitudes[self._write_idx] = magnitude
        self._timestamps[self._write_idx] = timestamp
        self._write_idx = (self._write_idx + 1) % self._buffer_size
        self._count += 1

    def _get_recent(self, n: int) -> np.ndarray:
        """Get the most recent n magnitudes from the ring buffer.

        Returns values in chronological order (oldest first).
        """
        available = min(n, self._count)
        if available == 0:
            return np.array([], dtype=np.float64)

        # Most recent `available` entries ending at write_idx - 1
        indices = np.arange(available)
        indices = (self._write_idx - available + indices) % self._buffer_size
        return self._magnitudes[indices]

    def update(
        self,
        surprise_magnitude: float,
        surprise_novelty: float,
        surprise_pca: np.ndarray,
        probe_deviations: dict,
        timestamp: float,
    ) -> SignalSnapshot:
        """Ingest a new divergence observation and compute composite signals.

        Args:
            surprise_magnitude: L2 norm of surprise_z.
            surprise_novelty: Mahalanobis distance.
            surprise_pca: PCA projection of surprise, shape (K,).
            probe_deviations: Dict mapping probe name to deviation norm.
            timestamp: Timestamp in seconds.

        Returns:
            SignalSnapshot with all composite signals.
        """
        # Push into ring buffer
        self._push(surprise_magnitude, timestamp)

        # Persistence: rolling mean at each window
        persistence = self._compute_persistence()

        # Acceleration: slope of magnitude over shortest window
        acceleration = self._compute_acceleration()

        # Entropy of PCA component magnitudes
        entropy = self._compute_pca_entropy(surprise_pca)

        return SignalSnapshot(
            timestamp=timestamp,
            surprise_magnitude=surprise_magnitude,
            surprise_persistence=persistence,
            surprise_acceleration=acceleration,
            surprise_novelty=surprise_novelty,
            surprise_entropy=entropy,
            probe_deviations=probe_deviations,
            is_warm=self.is_warm,
        )

    def _compute_persistence(self) -> np.ndarray:
        """Compute rolling mean of magnitude at each window.

        Returns:
            Shape (n_windows,). NaN for windows that are not yet full.
        """
        n_windows = len(self._window_sizes)
        persistence = np.full(n_windows, np.nan, dtype=np.float64)

        for i, w in enumerate(self._window_sizes):
            if self._count >= w:
                recent = self._get_recent(w)
                persistence[i] = np.mean(recent)

        return persistence

    def _compute_acceleration(self) -> float:
        """Compute surprise magnitude trend (first difference of rolling mean).

        Uses linear regression slope over the shortest persistence window
        for a smooth estimate. Returns NaN if insufficient data.

        Returns:
            Scalar acceleration value.
        """
        shortest_window = int(self._window_sizes[0])
        if self._count < 2:
            return float("nan")

        n = min(shortest_window, self._count)
        recent = self._get_recent(n)

        if len(recent) < 2:
            return float("nan")

        # Linear regression slope: y = a + b*t
        # b = (n * sum(t*y) - sum(t) * sum(y)) / (n * sum(t^2) - sum(t)^2)
        t = np.arange(len(recent), dtype=np.float64)
        n_pts = len(t)
        sum_t = np.sum(t)
        sum_y = np.sum(recent)
        sum_ty = np.sum(t * recent)
        sum_t2 = np.sum(t * t)

        denom = n_pts * sum_t2 - sum_t * sum_t
        if abs(denom) < 1e-12:
            return 0.0

        slope = (n_pts * sum_ty - sum_t * sum_y) / denom
        return float(slope)

    @staticmethod
    def _compute_pca_entropy(surprise_pca: np.ndarray) -> float:
        """Compute Shannon entropy of PCA component magnitudes.

        Normalizes absolute PCA component values to a probability distribution
        and computes entropy. Higher entropy = surprise spread across components.
        Lower entropy = surprise concentrated in few components.

        Args:
            surprise_pca: PCA projection, shape (K,).

        Returns:
            Scalar entropy value. Returns 0.0 if all components are zero.
        """
        magnitudes = np.abs(surprise_pca)
        total = np.sum(magnitudes)

        if total < 1e-15:
            return 0.0

        probs = magnitudes / total
        # Filter out zeros to avoid log(0)
        nonzero = probs[probs > 0]
        entropy = -np.sum(nonzero * np.log(nonzero))
        return float(entropy)

    def reset(self) -> None:
        """Reset the aggregator state."""
        self._magnitudes[:] = np.nan
        self._timestamps[:] = np.nan
        self._count = 0
        self._write_idx = 0
