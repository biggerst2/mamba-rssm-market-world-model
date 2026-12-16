"""MWM v2.1 — 5-head LightGBM decision model.

Five separate LightGBM models that collectively decide whether and how to trade:
    1. Direction  — binary classification: up (+1) vs down (-1)
    2. Magnitude  — regression: expected |move| in ticks
    3. Confidence — regression: predicted P(correct direction)
    4. Tradability — binary classification: tradable vs not
    5. Abstention  — binary classification: should abstain

Target: ~10K parameters per model (leaf values in gradient-boosted trees).
If parameter count grows significantly beyond this, something is wrong.

CRITICAL: The decision model is the ONLY component that sees trading gradients.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

try:
    import lightgbm as lgb
except ModuleNotFoundError:  # pragma: no cover - environment dependent
    lgb = None

logger = logging.getLogger(__name__)


# ===================================================================
# Configuration
# ===================================================================


@dataclass
class HeadConfig:
    """Configuration for a single LightGBM head.

    Attributes:
        objective: LightGBM objective function.
        metric: Evaluation metric.
        num_leaves: Maximum number of leaves per tree.
        learning_rate: Boosting learning rate.
        n_estimators: Maximum number of boosting rounds.
        min_child_samples: Minimum samples per leaf.
        subsample: Row subsampling ratio.
        colsample_bytree: Column subsampling ratio.
        reg_alpha: L1 regularization.
        reg_lambda: L2 regularization.
        early_stopping_rounds: Stop if no improvement for this many rounds.
        verbose: LightGBM verbosity (-1 = silent).
    """

    objective: str = "binary"
    metric: str = "auc"
    num_leaves: int = 31
    learning_rate: float = 0.05
    n_estimators: int = 500
    min_child_samples: int = 50
    subsample: float = 0.8
    colsample_bytree: float = 0.8
    reg_alpha: float = 0.1
    reg_lambda: float = 1.0
    early_stopping_rounds: int = 50
    verbose: int = -1

    def to_lgb_params(self) -> Dict[str, Any]:
        """Convert to LightGBM parameter dict."""
        return {
            "objective": self.objective,
            "metric": self.metric,
            "num_leaves": self.num_leaves,
            "learning_rate": self.learning_rate,
            "min_child_samples": self.min_child_samples,
            "subsample": self.subsample,
            "colsample_bytree": self.colsample_bytree,
            "reg_alpha": self.reg_alpha,
            "reg_lambda": self.reg_lambda,
            "verbose": self.verbose,
            "n_jobs": 1,
            "seed": 42,
        }


@dataclass
class DecisionModelConfig:
    """Configuration for the 5-head decision model.

    Attributes:
        direction: Config for direction head.
        magnitude: Config for magnitude head.
        confidence: Config for confidence head.
        tradability: Config for tradability head.
        abstention: Config for abstention head.
        feature_names: Ordered feature names (set by FeatureAssembler).
    """

    direction: HeadConfig = field(default_factory=lambda: HeadConfig(
        objective="binary", metric="auc",
    ))
    magnitude: HeadConfig = field(default_factory=lambda: HeadConfig(
        objective="regression", metric="rmse",
    ))
    confidence: HeadConfig = field(default_factory=lambda: HeadConfig(
        objective="regression", metric="rmse",
    ))
    tradability: HeadConfig = field(default_factory=lambda: HeadConfig(
        objective="binary", metric="auc",
    ))
    abstention: HeadConfig = field(default_factory=lambda: HeadConfig(
        objective="binary", metric="auc",
    ))
    feature_names: List[str] = field(default_factory=list)


# ===================================================================
# Decision output
# ===================================================================


@dataclass
class DecisionOutput:
    """Output from the decision model for a single timestep.

    Attributes:
        direction: +1 (go long) or -1 (go short).
        magnitude: Expected |move| in ticks.
        confidence: Predicted P(correct direction), range [0, 1].
        tradability: Predicted P(tradable), range [0, 1].
        abstention: True = don't trade this signal.
        raw_scores: Raw model outputs before thresholding.
    """

    direction: int
    magnitude: float
    confidence: float
    tradability: float
    abstention: bool
    raw_scores: Dict[str, float] = field(default_factory=dict)


# ===================================================================
# Decision Model
# ===================================================================


class DecisionModel:
    """5-head LightGBM decision model.

    Each head is a separate LightGBM model trained independently.
    The heads are:
        - direction: binary (up=1 vs down=0, maps to +1/-1)
        - magnitude: regression (|move| in ticks)
        - confidence: regression (P(correct), clipped to [0,1])
        - tradability: binary (tradable=1 vs not=0)
        - abstention: binary (abstain=1 vs trade=0)

    Args:
        config: DecisionModelConfig with per-head hyperparameters.
    """

    HEAD_NAMES = ["direction", "magnitude", "confidence", "tradability", "abstention"]

    def __init__(self, config: Optional[DecisionModelConfig] = None) -> None:
        self.config = config or DecisionModelConfig()
        self._heads: Dict[str, Optional[lgb.Booster]] = {
            name: None for name in self.HEAD_NAMES
        }
        self._feature_names: List[str] = list(self.config.feature_names)
        self._training_info: Dict[str, Any] = {}

    @property
    def is_trained(self) -> bool:
        """True if at least direction and magnitude heads have been trained."""
        return (
            self._heads.get("direction") is not None
            and self._heads.get("magnitude") is not None
        )

    def train(
        self,
        features: np.ndarray,
        labels: Dict[str, np.ndarray],
        val_features: Optional[np.ndarray] = None,
        val_labels: Optional[Dict[str, np.ndarray]] = None,
        feature_names: Optional[List[str]] = None,
    ) -> Dict[str, Dict[str, float]]:
        """Train all 5 heads.

        Args:
            features: Training feature matrix, shape (N, D).
            labels: Dict mapping head name to label array:
                - direction: int array of {0, 1} (0=down, 1=up).
                    Samples with original label 0 (timeout) should be
                    excluded before calling train.
                - magnitude: float array of |displacement| in ticks.
                - confidence: float array in [0, 1].
                - tradability: int array of {0, 1}.
                - abstention: int array of {0, 1}.
            val_features: Optional validation features for early stopping.
            val_labels: Optional validation labels.
            feature_names: Optional feature names. If None, uses config.

        Returns:
            Dict mapping head name to dict of training metrics.
        """
        _require_lightgbm()
        if feature_names is not None:
            self._feature_names = list(feature_names)
        elif not self._feature_names and features.shape[1] > 0:
            self._feature_names = [f"f_{i}" for i in range(features.shape[1])]

        metrics: Dict[str, Dict[str, float]] = {}

        for head_name in self.HEAD_NAMES:
            if head_name not in labels:
                logger.warning("No labels for head '%s', skipping", head_name)
                continue

            head_config = getattr(self.config, head_name)
            head_labels = labels[head_name]

            # Skip if all labels are the same (no signal)
            if np.std(head_labels) < 1e-10:
                logger.warning(
                    "Head '%s': labels have zero variance, skipping",
                    head_name,
                )
                continue

            head_val_labels = (
                val_labels[head_name] if val_labels and head_name in val_labels
                else None
            )

            head_metrics = self._train_head(
                head_name,
                head_config,
                features,
                head_labels,
                val_features,
                head_val_labels,
            )
            metrics[head_name] = head_metrics

        # Log parameter counts
        self._log_parameter_counts()

        return metrics

    def _train_head(
        self,
        name: str,
        config: HeadConfig,
        features: np.ndarray,
        labels: np.ndarray,
        val_features: Optional[np.ndarray],
        val_labels: Optional[np.ndarray],
    ) -> Dict[str, float]:
        """Train a single LightGBM head.

        Args:
            name: Head name for logging.
            config: HeadConfig with hyperparameters.
            features: (N, D) training features.
            labels: (N,) training labels.
            val_features: Optional (M, D) validation features.
            val_labels: Optional (M,) validation labels.

        Returns:
            Dict of training metrics.
        """
        _require_lightgbm()
        logger.info(
            "Training head '%s': N=%d, D=%d, objective=%s",
            name, features.shape[0], features.shape[1], config.objective,
        )

        params = config.to_lgb_params()

        train_set = lgb.Dataset(
            features, label=labels,
            feature_name=self._feature_names if self._feature_names else "auto",
            free_raw_data=False,
        )

        valid_sets = [train_set]
        valid_names = ["train"]
        callbacks = [lgb.log_evaluation(period=0)]

        if val_features is not None and val_labels is not None:
            val_set = lgb.Dataset(
                val_features, label=val_labels,
                reference=train_set,
                free_raw_data=False,
            )
            valid_sets.append(val_set)
            valid_names.append("valid")
            callbacks.append(
                lgb.early_stopping(config.early_stopping_rounds, verbose=False)
            )

        booster = lgb.train(
            params,
            train_set,
            num_boost_round=config.n_estimators,
            valid_sets=valid_sets,
            valid_names=valid_names,
            callbacks=callbacks,
        )

        self._heads[name] = booster

        # Collect metrics
        n_trees = booster.num_trees()
        n_leaves = _count_leaves(booster)
        best_iter = booster.best_iteration if booster.best_iteration > 0 else n_trees

        metrics = {
            "n_trees": float(n_trees),
            "n_leaves": float(n_leaves),
            "best_iteration": float(best_iter),
            "estimated_params": float(n_leaves),  # Each leaf = 1 parameter
        }

        logger.info(
            "Head '%s' trained: %d trees, %d leaves (~%d params), "
            "best_iter=%d",
            name, n_trees, n_leaves, n_leaves, best_iter,
        )

        return metrics

    def predict(
        self,
        features: np.ndarray,
        threshold_confidence: float = 0.5,
        threshold_tradability: float = 0.5,
        threshold_novelty: float = float("inf"),
        novelty_scores: Optional[np.ndarray] = None,
    ) -> List[DecisionOutput]:
        """Generate predictions for a batch of feature vectors.

        Args:
            features: (N, D) feature matrix.
            threshold_confidence: Minimum confidence to trade.
            threshold_tradability: Minimum tradability to trade.
            threshold_novelty: Maximum novelty before abstention.
            novelty_scores: Optional (N,) novelty values for abstention gate.

        Returns:
            List of N DecisionOutput objects.
        """
        if not self.is_trained:
            raise RuntimeError("Model not trained. Call train() first.")

        n = features.shape[0]
        results: List[DecisionOutput] = []

        # Get raw predictions from each head
        raw: Dict[str, np.ndarray] = {}
        for name in self.HEAD_NAMES:
            booster = self._heads[name]
            if booster is not None:
                raw[name] = booster.predict(features)
            else:
                # Default predictions
                if name == "direction":
                    raw[name] = np.full(n, 0.5)
                elif name == "magnitude":
                    raw[name] = np.zeros(n)
                elif name in ("confidence", "tradability"):
                    raw[name] = np.full(n, 0.5)
                else:  # abstention
                    raw[name] = np.zeros(n)

        for i in range(n):
            # Direction: probability of up, threshold at 0.5
            dir_prob = raw["direction"][i]
            direction = 1 if dir_prob > 0.5 else -1

            magnitude = max(0.0, raw["magnitude"][i])
            confidence = float(np.clip(raw["confidence"][i], 0.0, 1.0))
            tradability = float(np.clip(raw["tradability"][i], 0.0, 1.0))

            # Abstention gate
            abstention_raw = raw["abstention"][i]
            should_abstain = (
                abstention_raw > 0.5
                or confidence < threshold_confidence
                or tradability < threshold_tradability
            )
            if novelty_scores is not None:
                should_abstain = should_abstain or (
                    novelty_scores[i] > threshold_novelty
                )

            results.append(DecisionOutput(
                direction=direction,
                magnitude=magnitude,
                confidence=confidence,
                tradability=tradability,
                abstention=bool(should_abstain),
                raw_scores={
                    "direction": float(dir_prob),
                    "magnitude": float(raw["magnitude"][i]),
                    "confidence": float(raw["confidence"][i]),
                    "tradability": float(raw["tradability"][i]),
                    "abstention": float(abstention_raw),
                },
            ))

        return results

    def predict_raw(self, features: np.ndarray) -> Dict[str, np.ndarray]:
        """Get raw predictions from all heads without thresholding.

        Args:
            features: (N, D) feature matrix.

        Returns:
            Dict mapping head name to (N,) prediction array.
        """
        if not self.is_trained:
            raise RuntimeError("Model not trained. Call train() first.")

        raw: Dict[str, np.ndarray] = {}
        for name in self.HEAD_NAMES:
            booster = self._heads[name]
            if booster is not None:
                raw[name] = booster.predict(features)
            else:
                raw[name] = np.zeros(features.shape[0])
        return raw

    def feature_importance(
        self,
        importance_type: str = "gain",
    ) -> Dict[str, Dict[str, float]]:
        """Get feature importance for all trained heads.

        Args:
            importance_type: 'gain', 'split', or 'weight'.

        Returns:
            Dict mapping head name to dict of feature name -> importance.
        """
        result: Dict[str, Dict[str, float]] = {}
        for name, booster in self._heads.items():
            if booster is None:
                continue
            importances = booster.feature_importance(
                importance_type=importance_type
            )
            names = self._feature_names or [
                f"f_{i}" for i in range(len(importances))
            ]
            result[name] = dict(zip(names, importances.tolist()))
        return result

    def count_parameters(self) -> Dict[str, int]:
        """Count parameters (leaf values) per head.

        Returns:
            Dict mapping head name to parameter count.
        """
        counts: Dict[str, int] = {}
        total = 0
        for name, booster in self._heads.items():
            if booster is not None:
                n_leaves = _count_leaves(booster)
                counts[name] = n_leaves
                total += n_leaves
            else:
                counts[name] = 0
        counts["total"] = total
        return counts

    def _log_parameter_counts(self) -> None:
        """Log parameter counts and warn if over budget."""
        counts = self.count_parameters()
        for name, count in counts.items():
            if name == "total":
                continue
            if count > 15_000:
                logger.warning(
                    "Head '%s' has %d parameters (>15K). "
                    "Consider reducing num_leaves or n_estimators.",
                    name, count,
                )
            else:
                logger.info("Head '%s': %d parameters", name, count)

        logger.info("Total decision model parameters: %d", counts["total"])

    def save(self, path: str | Path) -> None:
        """Save all trained heads to disk.

        Args:
            path: Directory to save model files.
        """
        _require_lightgbm()
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)

        for name, booster in self._heads.items():
            if booster is not None:
                booster.save_model(str(path / f"{name}.txt"))

        # Save metadata
        meta = {
            "backend": "lightgbm",
            "feature_names": self._feature_names,
            "training_info": self._training_info,
            "parameter_counts": self.count_parameters(),
        }
        with open(path / "decision_meta.json", "w") as f:
            json.dump(meta, f, indent=2)

        logger.info("Saved decision model to %s", path)

    def load(self, path: str | Path) -> None:
        """Load all heads from disk.

        Args:
            path: Directory containing model files.
        """
        _require_lightgbm()
        path = Path(path)

        for name in self.HEAD_NAMES:
            model_path = path / f"{name}.txt"
            if model_path.exists():
                self._heads[name] = lgb.Booster(model_file=str(model_path))
                logger.info("Loaded head '%s' from %s", name, model_path)
            else:
                logger.warning("Head '%s' not found at %s", name, model_path)

        # Load metadata
        meta_path = path / "decision_meta.json"
        if meta_path.exists():
            with open(meta_path) as f:
                meta = json.load(f)
            self._feature_names = meta.get("feature_names", [])
            self._training_info = meta.get("training_info", {})

        self._log_parameter_counts()


# ===================================================================
# Utilities
# ===================================================================


def _count_leaves(booster: lgb.Booster) -> int:
    """Count total number of leaf nodes across all trees in a booster.

    Each leaf stores one parameter (the leaf value), so this equals
    the effective parameter count.

    Args:
        booster: Trained LightGBM Booster.

    Returns:
        Total number of leaves.
    """
    model_dump = booster.dump_model()
    total_leaves = 0
    for tree_info in model_dump.get("tree_info", []):
        total_leaves += tree_info.get("num_leaves", 0)
    return total_leaves


def _require_lightgbm() -> None:
    """Raise a clear error when the legacy backend is unavailable."""
    if lgb is None:
        raise RuntimeError(
            "lightgbm is not installed. Use the neural decision backend or "
            "install lightgbm to use the legacy DecisionModel."
        )


def prepare_direction_labels(
    raw_labels: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Prepare direction labels for binary classification.

    Filters out timeout samples (label=0) and maps:
        +1 -> 1 (up)
        -1 -> 0 (down)

    Args:
        raw_labels: Array of {-1, 0, +1} direction labels.

    Returns:
        (mask, binary_labels) where mask selects non-timeout samples
        and binary_labels maps +1->1, -1->0.
    """
    mask = raw_labels != 0
    binary = np.where(raw_labels[mask] == 1, 1, 0).astype(np.float64)
    return mask, binary
