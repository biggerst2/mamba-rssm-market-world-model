"""MWM v2.1 — Channel B: Interpretable linear probes.

Frozen linear probes from r_t to interpretable market quantities. Each probe
is a simple W @ r + b (linear regression). Probes exist for audit and
interpretability, not performance.

Inference is pure numpy. PyTorch is used only in ProbeTrainer for weight
fitting during Phase 1.

Probe divergence: for each probe, compare what it extracts from imagined
r_{t+1} vs actual r_{t+1}. This gives interpretable surprise: "the model
expected spread to be X but it was Y".
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

logger = logging.getLogger(__name__)

# Probe names in canonical order.
PROBE_NAMES = [
    "spread",
    "depth",
    "flow",
    "volatility",
    "imbalance",
    "cancel_rate",
]

# Default output dimensions for each probe.
PROBE_OUTPUT_DIMS = {
    "spread": 1,
    "depth": 10,      # top 5 levels x 2 sides
    "flow": 1,
    "volatility": 1,
    "imbalance": 1,
    "cancel_rate": 1,
}


@dataclass
class ProbeDeviation:
    """Interpretable probe divergence for a single probe at one timestep.

    Attributes:
        name: Probe name (e.g. "spread", "depth").
        predicted_value: What the probe extracts from imagined r_{t+1}.
        actual_value: What the probe extracts from actual r_{t+1}.
        deviation: Difference (actual - predicted), per output dimension.
        deviation_norm: L2 norm of deviation (scalar summary).
    """

    name: str
    predicted_value: np.ndarray
    actual_value: np.ndarray
    deviation: np.ndarray
    deviation_norm: float

    def to_dict(self) -> Dict:
        """Convert to JSON-serializable dict for logging."""
        return {
            "name": self.name,
            "predicted_value": self.predicted_value.tolist(),
            "actual_value": self.actual_value.tolist(),
            "deviation": self.deviation.tolist(),
            "deviation_norm": self.deviation_norm,
        }


class LinearProbe:
    """Frozen linear probe: prediction = W @ r + b.

    All computation is pure numpy. No trainable parameters at inference.

    Args:
        weight: Weight matrix of shape (output_dim, input_dim).
        bias: Bias vector of shape (output_dim,).
        name: Human-readable probe name.
    """

    def __init__(
        self,
        weight: np.ndarray,
        bias: np.ndarray,
        name: str = "",
    ) -> None:
        if weight.ndim != 2:
            raise ValueError(f"weight must be 2-D, got shape {weight.shape}")
        if bias.ndim != 1:
            raise ValueError(f"bias must be 1-D, got shape {bias.shape}")
        if weight.shape[0] != bias.shape[0]:
            raise ValueError(
                f"weight rows ({weight.shape[0]}) != bias length ({bias.shape[0]})"
            )

        self.weight = np.ascontiguousarray(weight, dtype=np.float64)
        self.bias = np.ascontiguousarray(bias, dtype=np.float64)
        self.name = name
        self.input_dim = weight.shape[1]
        self.output_dim = weight.shape[0]

    def predict(self, r_t: np.ndarray) -> np.ndarray:
        """Predict interpretable quantity from representation.

        Args:
            r_t: Representation vector(s). Shape (d,) for single sample
                or (N, d) for batch.

        Returns:
            Prediction. Shape (output_dim,) for single or (N, output_dim) for batch.
        """
        if r_t.ndim == 1:
            return self.weight @ r_t + self.bias
        else:
            # (N, d) @ (d, output_dim) + (output_dim,) -> (N, output_dim)
            return r_t @ self.weight.T + self.bias


class ProbeBank:
    """Collection of all interpretable probes.

    Manages probe predictions, divergence computation, and structured logging.

    Args:
        probes: Dict mapping probe name to LinearProbe instance.
        log_path: Optional path for JSON lines divergence log file.
    """

    def __init__(
        self,
        probes: Dict[str, LinearProbe],
        log_path: Optional[str | Path] = None,
    ) -> None:
        self._probes = probes
        self._log_file = None
        if log_path is not None:
            log_path = Path(log_path)
            log_path.parent.mkdir(parents=True, exist_ok=True)
            self._log_file = open(log_path, "a")
            logger.info("Probe divergence logging to %s", log_path)

    @property
    def probe_names(self) -> List[str]:
        """Names of all registered probes."""
        return list(self._probes.keys())

    @property
    def probes(self) -> Dict[str, LinearProbe]:
        """Access probes dict."""
        return self._probes

    def predict_all(self, r_t: np.ndarray) -> Dict[str, np.ndarray]:
        """Run all probes on a representation vector.

        Args:
            r_t: Shape (d,) or (N, d).

        Returns:
            Dict mapping probe name to prediction array.
        """
        return {name: probe.predict(r_t) for name, probe in self._probes.items()}

    def compute_divergence(
        self,
        imagined_r_t: np.ndarray,
        actual_r_t: np.ndarray,
        timestamp: Optional[float] = None,
    ) -> List[ProbeDeviation]:
        """Compute probe divergence between imagined and actual representations.

        For each probe, computes what the probe extracts from imagined r_{t+1}
        vs actual r_{t+1}, giving interpretable surprise.

        Args:
            imagined_r_t: World model predicted mean for r_{t+1}, shape (d,).
            actual_r_t: Actual perception representation r_{t+1}, shape (d,).
            timestamp: Optional timestamp for logging.

        Returns:
            List of ProbeDeviation, one per probe.
        """
        deviations = []
        ts = timestamp if timestamp is not None else time.time()

        for name, probe in self._probes.items():
            pred_val = probe.predict(imagined_r_t)
            actual_val = probe.predict(actual_r_t)
            deviation = actual_val - pred_val
            deviation_norm = float(np.linalg.norm(deviation))

            dev = ProbeDeviation(
                name=name,
                predicted_value=pred_val,
                actual_value=actual_val,
                deviation=deviation,
                deviation_norm=deviation_norm,
            )
            deviations.append(dev)

            # Log to disk if configured
            if self._log_file is not None:
                log_entry = {
                    "timestamp": ts,
                    **dev.to_dict(),
                }
                self._log_file.write(json.dumps(log_entry) + "\n")

        # Flush log after each divergence computation
        if self._log_file is not None:
            self._log_file.flush()

        return deviations

    def divergence_to_feature_vector(
        self, deviations: List[ProbeDeviation]
    ) -> np.ndarray:
        """Flatten probe deviations into a feature vector.

        Uses deviation_norm for each probe (scalar per probe).

        Args:
            deviations: List of ProbeDeviation from compute_divergence().

        Returns:
            1-D array of shape (n_probes,) with deviation norms.
        """
        return np.array([d.deviation_norm for d in deviations])

    def save(self, path: str | Path) -> None:
        """Save all probe weights to disk as numpy .npz.

        Args:
            path: File path for the .npz file.
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        save_dict = {}
        for name, probe in self._probes.items():
            save_dict[f"{name}_weight"] = probe.weight
            save_dict[f"{name}_bias"] = probe.bias

        # Also save the probe names for ordered loading
        save_dict["_probe_names"] = np.array(list(self._probes.keys()), dtype=object)

        np.savez(path, **save_dict)
        logger.info("Saved %d probes to %s", len(self._probes), path)

    @classmethod
    def load(
        cls,
        path: str | Path,
        log_path: Optional[str | Path] = None,
    ) -> "ProbeBank":
        """Load frozen probes from disk.

        Args:
            path: File path to the .npz file.
            log_path: Optional path for divergence log.

        Returns:
            ProbeBank with loaded probes.
        """
        data = np.load(path, allow_pickle=True)
        probe_names = list(data["_probe_names"])

        probes = {}
        for name in probe_names:
            weight = data[f"{name}_weight"]
            bias = data[f"{name}_bias"]
            probes[name] = LinearProbe(weight=weight, bias=bias, name=name)

        logger.info("Loaded %d probes from %s", len(probes), path)
        return cls(probes=probes, log_path=log_path)

    def close(self) -> None:
        """Close the log file if open."""
        if self._log_file is not None:
            self._log_file.close()
            self._log_file = None

    def __del__(self) -> None:
        self.close()


class ProbeTrainer:
    """Train linear probes via OLS or single-epoch SGD.

    PyTorch is used here ONLY for GPU-accelerated linear regression
    during training. The resulting weights are exported as numpy arrays.

    This class is NOT used at inference.
    """

    @staticmethod
    def train_ols(
        r_t_data: np.ndarray,
        targets: np.ndarray,
        name: str = "",
    ) -> tuple[LinearProbe, Dict[str, float]]:
        """Train a linear probe via ordinary least squares.

        Args:
            r_t_data: Representation vectors, shape (N, d).
            targets: Ground truth targets, shape (N, output_dim) or (N,).
            name: Probe name.

        Returns:
            (LinearProbe with fitted weights, dict of training statistics)
        """
        if targets.ndim == 1:
            targets = targets[:, None]

        n, d = r_t_data.shape
        _, output_dim = targets.shape

        # Append bias column: [r_t, 1]
        X = np.hstack([r_t_data, np.ones((n, 1))])

        # OLS: W = (X^T X)^{-1} X^T Y
        # Use numpy lstsq for numerical stability
        params, residuals, rank, sv = np.linalg.lstsq(X, targets, rcond=None)

        # params shape: (d+1, output_dim)
        weight = params[:d].T  # (output_dim, d)
        bias = params[d].flatten()  # (output_dim,)

        # Compute R-squared
        predictions = X @ params  # (N, output_dim)
        ss_res = np.sum((targets - predictions) ** 2, axis=0)
        ss_tot = np.sum((targets - np.mean(targets, axis=0)) ** 2, axis=0)
        r_squared = 1.0 - ss_res / np.maximum(ss_tot, 1e-10)

        # Residual statistics
        residuals_all = targets - predictions
        residual_std = np.std(residuals_all, axis=0)

        stats = {
            "r_squared_mean": float(np.mean(r_squared)),
            "r_squared_per_dim": r_squared.tolist(),
            "residual_std_mean": float(np.mean(residual_std)),
            "residual_std_per_dim": residual_std.tolist(),
            "n_samples": n,
            "input_dim": d,
            "output_dim": output_dim,
        }

        logger.info(
            "Probe '%s': R²=%.4f, residual_std=%.4f (N=%d, d=%d -> %d)",
            name,
            stats["r_squared_mean"],
            stats["residual_std_mean"],
            n,
            d,
            output_dim,
        )

        return LinearProbe(weight=weight, bias=bias, name=name), stats

    @staticmethod
    def train_all(
        r_t_data: np.ndarray,
        targets_dict: Dict[str, np.ndarray],
    ) -> tuple[Dict[str, LinearProbe], Dict[str, Dict[str, float]]]:
        """Train all probes via OLS.

        Args:
            r_t_data: Representation vectors, shape (N, d).
            targets_dict: Dict mapping probe name to target array.
                Each target has shape (N, output_dim) or (N,).

        Returns:
            (dict of probes, dict of training stats per probe)
        """
        probes = {}
        all_stats = {}

        for name, targets in targets_dict.items():
            probe, stats = ProbeTrainer.train_ols(r_t_data, targets, name=name)
            probes[name] = probe
            all_stats[name] = stats

        return probes, all_stats
