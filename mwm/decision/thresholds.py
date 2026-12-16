"""MWM v2.1 — Ex ante threshold calibration.

All thresholds are declared BEFORE training and NEVER adjusted after seeing
trading results. This module provides the ThresholdManager for computing,
persisting, and verifying threshold configurations.

Threshold integrity is ensured via:
    1. Declared percentiles are stored in a versioned config file
    2. A SHA-256 hash of the config is computed and stored
    3. At training time, the hash is verified before proceeding
    4. Thresholds are NEVER optimized against PnL

Threshold definitions:
    threshold_conf     — percentile of confidence distribution
    threshold_trad     — percentile matching tradable base rate
    threshold_read     — percentile of readability distribution
    threshold_fals     — z-score level of composite mismatch
    threshold_novelty  — percentile of OOD (Mahalanobis) distribution
"""

from __future__ import annotations

import hashlib
import json
import logging
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class ThresholdDeclaration:
    """Pre-declared threshold percentiles and their rationale.

    These are set BEFORE training begins and NEVER changed after seeing results.

    Attributes:
        confidence_percentile: Percentile of confidence distribution for
            minimum trade confidence. Default 50 = median.
        tradability_percentile: Percentile of tradability distribution.
            Set to approximate the labeled tradable base rate. Default 60.
        readability_percentile: Percentile of readability (inverse entropy)
            distribution. Default 75 = upper quartile.
        falsification_z: Z-score threshold for composite mismatch.
            Samples above this are flagged as contradictory. Default 2.0.
        novelty_percentile: Percentile of Mahalanobis distance distribution.
            Above this = OOD. Default 95.
        surprise_percentiles: Percentiles for surprise magnitude binning.
            Used for feature engineering and monitoring. Default [50, 75, 90, 95].
    """

    confidence_percentile: float = 50.0
    tradability_percentile: float = 60.0
    readability_percentile: float = 75.0
    falsification_z: float = 2.0
    novelty_percentile: float = 95.0
    surprise_percentiles: list = field(
        default_factory=lambda: [50.0, 75.0, 90.0, 95.0]
    )

    # Rationale for each choice (documentation-only, not used in computation)
    rationale: Dict[str, str] = field(default_factory=lambda: {
        "confidence_percentile": (
            "Median: trade only when model is more confident than "
            "half the historical distribution. Conservative baseline."
        ),
        "tradability_percentile": (
            "60th percentile: slightly above median to filter marginal "
            "opportunities. Matches approximate labeled tradable rate."
        ),
        "readability_percentile": (
            "75th percentile: require upper-quartile readability. "
            "Low-readability states indicate unclear world model representations."
        ),
        "falsification_z": (
            "2.0 sigma: flag samples where model heads disagree at >2 sigma. "
            "Standard outlier threshold."
        ),
        "novelty_percentile": (
            "95th percentile: flag top 5% most novel states as OOD. "
            "These are states the world model has rarely seen."
        ),
    })


@dataclass
class ThresholdValues:
    """Concrete threshold values computed from data statistics.

    These are derived from the declared percentiles applied to the training
    data distribution.

    Attributes:
        confidence: Minimum confidence score to trade.
        tradability: Minimum tradability score to trade.
        readability: Minimum readability score.
        falsification: Maximum composite mismatch z-score.
        novelty: Maximum Mahalanobis distance before OOD flag.
        surprise_bins: Surprise magnitude values at declared percentiles.
    """

    confidence: float = 0.5
    tradability: float = 0.5
    readability: float = 0.5
    falsification: float = 2.0
    novelty: float = 5.0
    surprise_bins: list = field(default_factory=list)


@dataclass
class ThresholdConfig:
    """Complete threshold configuration with provenance.

    Attributes:
        declaration: Pre-declared percentiles.
        values: Computed threshold values (populated after declare()).
        timestamp: ISO-8601 timestamp of when thresholds were declared.
        data_hash: SHA-256 hash of the training data used for statistics.
        config_hash: SHA-256 hash of this config (for integrity checking).
        version: Config version string.
    """

    declaration: ThresholdDeclaration = field(
        default_factory=ThresholdDeclaration
    )
    values: ThresholdValues = field(default_factory=ThresholdValues)
    timestamp: str = ""
    data_hash: str = ""
    config_hash: str = ""
    version: str = "1.0.0"


class ThresholdManager:
    """Manages ex ante threshold declaration, computation, and verification.

    Usage:
        1. Create manager with ThresholdDeclaration
        2. Call declare() with training data statistics
        3. Call save() to persist with hash
        4. At training time, call load() and verify_hash()

    Args:
        declaration: Pre-declared threshold percentiles.
    """

    def __init__(
        self,
        declaration: Optional[ThresholdDeclaration] = None,
    ) -> None:
        self._declaration = declaration or ThresholdDeclaration()
        self._config: Optional[ThresholdConfig] = None

    @property
    def config(self) -> ThresholdConfig:
        """Access the current threshold config."""
        if self._config is None:
            raise RuntimeError(
                "Thresholds not yet declared. Call declare() first."
            )
        return self._config

    @property
    def values(self) -> ThresholdValues:
        """Access computed threshold values."""
        return self.config.values

    def declare(
        self,
        confidence_scores: np.ndarray,
        tradability_scores: np.ndarray,
        novelty_scores: np.ndarray,
        surprise_magnitudes: np.ndarray,
        readability_scores: Optional[np.ndarray] = None,
        data_hash: str = "",
    ) -> ThresholdConfig:
        """Compute thresholds from training data statistics.

        This should be called ONCE before training begins. The resulting
        thresholds are immutable.

        Args:
            confidence_scores: Confidence distribution from validation,
                shape (N,). If from a held-out set, these are proxy scores.
            tradability_scores: Tradability distribution, shape (N,).
            novelty_scores: Mahalanobis distance distribution, shape (N,).
            surprise_magnitudes: Surprise magnitude distribution, shape (N,).
            readability_scores: Optional readability distribution, shape (N,).
                If None, readability threshold is set from surprise entropy.
            data_hash: Hash of the training data for provenance.

        Returns:
            ThresholdConfig with computed values and integrity hash.
        """
        decl = self._declaration

        # Compute threshold values from percentiles
        values = ThresholdValues(
            confidence=float(
                np.percentile(confidence_scores, decl.confidence_percentile)
            ),
            tradability=float(
                np.percentile(tradability_scores, decl.tradability_percentile)
            ),
            readability=float(
                np.percentile(readability_scores, decl.readability_percentile)
            ) if readability_scores is not None else 0.0,
            falsification=decl.falsification_z,
            novelty=float(
                np.percentile(novelty_scores, decl.novelty_percentile)
            ),
            surprise_bins=[
                float(np.percentile(surprise_magnitudes, p))
                for p in decl.surprise_percentiles
            ],
        )

        timestamp = datetime.now(timezone.utc).isoformat()

        self._config = ThresholdConfig(
            declaration=decl,
            values=values,
            timestamp=timestamp,
            data_hash=data_hash,
            version="1.0.0",
        )

        # Compute and store config hash
        self._config.config_hash = self._compute_hash(self._config)

        logger.info(
            "Thresholds declared at %s: conf=%.4f, trad=%.4f, "
            "novelty=%.4f, hash=%s",
            timestamp,
            values.confidence,
            values.tradability,
            values.novelty,
            self._config.config_hash[:16],
        )

        return self._config

    def apply(
        self,
        confidence_scores: np.ndarray,
        tradability_scores: np.ndarray,
        novelty_scores: np.ndarray,
    ) -> np.ndarray:
        """Apply thresholds to model outputs to determine abstention.

        Args:
            confidence_scores: (N,) model confidence predictions.
            tradability_scores: (N,) model tradability predictions.
            novelty_scores: (N,) surprise novelty values.

        Returns:
            Boolean array (N,): True = should trade, False = abstain.
        """
        v = self.values
        should_trade = (
            (confidence_scores >= v.confidence)
            & (tradability_scores >= v.tradability)
            & (novelty_scores <= v.novelty)
        )
        return should_trade

    def save(self, path: str | Path) -> None:
        """Save threshold config to JSON file.

        Args:
            path: Path to save the JSON config file.
        """
        cfg = self.config
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        data = _config_to_dict(cfg)
        with open(path, "w") as f:
            json.dump(data, f, indent=2)

        logger.info("Saved threshold config to %s (hash=%s)", path, cfg.config_hash[:16])

    @classmethod
    def load(cls, path: str | Path) -> "ThresholdManager":
        """Load threshold config from JSON file.

        Args:
            path: Path to the JSON config file.

        Returns:
            ThresholdManager with loaded config.
        """
        with open(path) as f:
            data = json.load(f)

        config = _dict_to_config(data)
        manager = cls(declaration=config.declaration)
        manager._config = config

        logger.info(
            "Loaded threshold config from %s (hash=%s, timestamp=%s)",
            path,
            config.config_hash[:16],
            config.timestamp,
        )

        return manager

    def verify_hash(self) -> bool:
        """Verify the integrity of the loaded config.

        Returns:
            True if the config hash matches, False if tampered.
        """
        cfg = self.config
        expected = self._compute_hash(cfg)
        matches = expected == cfg.config_hash

        if not matches:
            logger.error(
                "Threshold config hash mismatch! Expected %s, got %s. "
                "Config may have been tampered with.",
                expected[:16],
                cfg.config_hash[:16],
            )
        else:
            logger.info("Threshold config hash verified: %s", cfg.config_hash[:16])

        return matches

    @staticmethod
    def _compute_hash(config: ThresholdConfig) -> str:
        """Compute SHA-256 hash of the threshold config.

        Hashes the declaration + values + timestamp + data_hash.
        Does NOT include config_hash itself (circular dependency).

        Args:
            config: ThresholdConfig to hash.

        Returns:
            Hex-encoded SHA-256 hash string.
        """
        data = _config_to_dict(config)
        # Remove config_hash to avoid circularity
        data.pop("config_hash", None)

        canonical = json.dumps(data, sort_keys=True, default=str)
        return hashlib.sha256(canonical.encode()).hexdigest()


# ===================================================================
# Serialization helpers
# ===================================================================


def _config_to_dict(config: ThresholdConfig) -> Dict[str, Any]:
    """Convert ThresholdConfig to a JSON-serializable dict."""
    return {
        "declaration": {
            "confidence_percentile": config.declaration.confidence_percentile,
            "tradability_percentile": config.declaration.tradability_percentile,
            "readability_percentile": config.declaration.readability_percentile,
            "falsification_z": config.declaration.falsification_z,
            "novelty_percentile": config.declaration.novelty_percentile,
            "surprise_percentiles": config.declaration.surprise_percentiles,
            "rationale": config.declaration.rationale,
        },
        "values": {
            "confidence": config.values.confidence,
            "tradability": config.values.tradability,
            "readability": config.values.readability,
            "falsification": config.values.falsification,
            "novelty": config.values.novelty,
            "surprise_bins": config.values.surprise_bins,
        },
        "timestamp": config.timestamp,
        "data_hash": config.data_hash,
        "config_hash": config.config_hash,
        "version": config.version,
    }


def _dict_to_config(data: Dict[str, Any]) -> ThresholdConfig:
    """Convert dict back to ThresholdConfig."""
    decl_data = data.get("declaration", {})
    val_data = data.get("values", {})

    declaration = ThresholdDeclaration(
        confidence_percentile=decl_data.get("confidence_percentile", 50.0),
        tradability_percentile=decl_data.get("tradability_percentile", 60.0),
        readability_percentile=decl_data.get("readability_percentile", 75.0),
        falsification_z=decl_data.get("falsification_z", 2.0),
        novelty_percentile=decl_data.get("novelty_percentile", 95.0),
        surprise_percentiles=decl_data.get(
            "surprise_percentiles", [50.0, 75.0, 90.0, 95.0]
        ),
        rationale=decl_data.get("rationale", {}),
    )

    values = ThresholdValues(
        confidence=val_data.get("confidence", 0.5),
        tradability=val_data.get("tradability", 0.5),
        readability=val_data.get("readability", 0.5),
        falsification=val_data.get("falsification", 2.0),
        novelty=val_data.get("novelty", 5.0),
        surprise_bins=val_data.get("surprise_bins", []),
    )

    return ThresholdConfig(
        declaration=declaration,
        values=values,
        timestamp=data.get("timestamp", ""),
        data_hash=data.get("data_hash", ""),
        config_hash=data.get("config_hash", ""),
        version=data.get("version", "1.0.0"),
    )
