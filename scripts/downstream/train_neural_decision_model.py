#!/usr/bin/env python3
"""Train the neural decision backend on packaged MWM feature artifacts."""

from __future__ import annotations

import json
import logging
import time
from bisect import bisect_left
from pathlib import Path
from typing import Dict, List

import numpy as np
import yaml

from mwm.decision.neural_model import (
    NeuralDecisionModel,
    NeuralDecisionModelConfig,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

TOKEN_DIR = Path("mwm/data/processed")
FEATURE_DIR = Path("mwm/data/features")
RESULTS_DIR = Path("results")
SPLIT_DIR = Path("mwm/data/processed")
CONFIG_PATH = Path("mwm/configs/decision.yaml")
OUTPUT_DIR = Path("mwm/checkpoints/decision_neural")
TICK_SIZE = 0.25
HORIZON_S = 10


def compute_labels(
    dates: List[str],
    token_dir: Path,
    feature_timestamps: np.ndarray,
    horizon_s: int = 10,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute forward returns and a validity mask for saved feature timestamps."""
    returns_ticks: List[float] = []
    valid_mask: List[bool] = []
    feature_timestamps = np.asarray(feature_timestamps, dtype=np.int64)

    for date_str in sorted(dates):
        token_path = token_dir / f"{date_str}_tokens.npy"
        if not token_path.exists():
            continue

        tokens = np.load(token_path)
        ts_events = tokens["ts_event"]
        mid_prices = tokens["mid_price"]
        if len(ts_events) == 0:
            continue

        day_mask = (
            (feature_timestamps >= ts_events[0])
            & (feature_timestamps <= ts_events[-1])
        )
        day_feature_ts = feature_timestamps[day_mask]
        horizon_ns = horizon_s * 1_000_000_000

        for t in day_feature_ts:
            ev_idx = min(bisect_left(ts_events, t), len(ts_events) - 1)
            future_idx = bisect_left(ts_events, t + horizon_ns)
            if future_idx >= len(ts_events):
                returns_ticks.append(0.0)
                valid_mask.append(False)
                continue

            mid_now = mid_prices[ev_idx]
            mid_future = mid_prices[future_idx]
            returns_ticks.append((mid_future - mid_now) / TICK_SIZE)
            valid_mask.append(True)

    return (
        np.asarray(returns_ticks, dtype=np.float32),
        np.asarray(valid_mask, dtype=bool),
    )


def build_targets(returns_ticks: np.ndarray, cost_ticks: float) -> Dict[str, np.ndarray]:
    """Build provisional cost-aware neural targets."""
    magnitude = np.abs(returns_ticks).astype(np.float32)
    direction = (returns_ticks > 0).astype(np.float32)
    tradability = (magnitude > cost_ticks).astype(np.float32)
    utility = (magnitude - cost_ticks).astype(np.float32)
    utility = np.clip(utility, -cost_ticks, None)
    return {
        "direction": direction,
        "magnitude": magnitude,
        "tradability": tradability,
        "utility": utility,
    }


def accuracy_score(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    pred = (y_prob >= 0.5).astype(np.float32)
    return float(np.mean(pred == y_true))


def main() -> None:
    t0 = time.time()
    with open(CONFIG_PATH) as f:
        raw_config = yaml.safe_load(f)
    decision_cfg = raw_config.get("decision", {})
    neural_cfg = decision_cfg.get("neural_model", {})
    label_cfg = decision_cfg.get("labels", {})
    cost_ticks = float(label_cfg.get("spread_ticks", 0.5)) + float(
        label_cfg.get("fee_ticks", 0.1)
    )

    splits: Dict[str, List[str]] = {}
    for name in ["train", "val", "test"]:
        with open(SPLIT_DIR / f"split_{name}.txt") as f:
            splits[name] = [line.strip() for line in f if line.strip()]

    features: Dict[str, np.ndarray] = {}
    feature_names: Dict[str, List[str]] = {}
    feature_timestamps: Dict[str, np.ndarray] = {}
    labels: Dict[str, Dict[str, np.ndarray]] = {}

    for name in ["train", "val", "test"]:
        data = np.load(FEATURE_DIR / f"{name}_features.npz")
        features[name] = data["features"].astype(np.float32)
        feature_timestamps[name] = data["timestamps"]
        feature_names[name] = (
            [str(value) for value in data["feature_names"]]
            if "feature_names" in data
            else [f"f_{i}" for i in range(features[name].shape[1])]
        )
        returns_ticks, valid_mask = compute_labels(
            splits[name],
            TOKEN_DIR,
            feature_timestamps[name],
            horizon_s=HORIZON_S,
        )

        n = min(len(features[name]), len(returns_ticks))
        features[name] = features[name][:n]
        returns_ticks = returns_ticks[:n]
        valid_mask = valid_mask[:n]
        features[name] = features[name][valid_mask]
        labels[name] = build_targets(returns_ticks[valid_mask], cost_ticks)

        logger.info(
            "Loaded %s: features=%s valid=%d mean_ret=%.3f std_ret=%.3f",
            name,
            features[name].shape,
            len(features[name]),
            float(returns_ticks[valid_mask].mean()) if valid_mask.any() else 0.0,
            float(returns_ticks[valid_mask].std()) if valid_mask.any() else 0.0,
        )

    model_config = NeuralDecisionModelConfig(
        input_dim=features["train"].shape[1],
        hidden_dims=list(neural_cfg.get("hidden_dims", [192, 96])),
        dropout=float(neural_cfg.get("dropout", 0.10)),
        activation=str(neural_cfg.get("activation", "gelu")),
        threshold_confidence=float(
            neural_cfg.get("thresholds", {}).get("confidence", 0.55)
        ),
        threshold_tradability=float(
            neural_cfg.get("thresholds", {}).get("tradability", 0.55)
        ),
        threshold_utility=float(
            neural_cfg.get("thresholds", {}).get("utility_ticks", 0.0)
        ),
        feature_names=feature_names["train"],
    )
    model = NeuralDecisionModel(model_config)

    training_cfg = neural_cfg.get("training", {})
    fit_info = model.fit(
        features["train"],
        labels["train"],
        val_features=features["val"],
        val_labels=labels["val"],
        batch_size=int(training_cfg.get("batch_size", 512)),
        max_epochs=int(training_cfg.get("max_epochs", 40)),
        learning_rate=float(training_cfg.get("learning_rate", 1e-3)),
        weight_decay=float(training_cfg.get("weight_decay", 1e-4)),
        patience=int(training_cfg.get("patience", 8)),
        device=str(training_cfg.get("device", "cpu")),
    )

    model.save(OUTPUT_DIR)
    raw_test = model.predict_raw(features["test"])
    decisions = model.predict(features["test"])

    test_acc = accuracy_score(labels["test"]["direction"], raw_test["direction"])
    mag_mae = float(
        np.mean(np.abs(raw_test["magnitude"] - labels["test"]["magnitude"]))
    )
    utility_mae = float(
        np.mean(np.abs(raw_test["utility"] - labels["test"]["utility"]))
    )
    trade_rate = float(
        np.mean([0.0 if out.abstention else 1.0 for out in decisions])
    )
    tradability_rate = float(np.mean(raw_test["tradability"] >= 0.5))

    results = {
        "direction_accuracy": test_acc,
        "magnitude_mae_ticks": mag_mae,
        "utility_mae_ticks": utility_mae,
        "trade_rate": trade_rate,
        "predicted_tradability_rate": tradability_rate,
        "fit_info": fit_info,
        "parameter_counts": model.count_parameters(),
        "cost_ticks": cost_ticks,
        "horizon_seconds": HORIZON_S,
        "elapsed_seconds": time.time() - t0,
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(RESULTS_DIR / "neural_decision_model_results.json", "w") as f:
        json.dump(results, f, indent=2)

    with open(OUTPUT_DIR / "training_provenance.json", "w") as f:
        json.dump(
            {
                "config_path": str(CONFIG_PATH),
                "results_path": str(RESULTS_DIR / "neural_decision_model_results.json"),
                "elapsed_seconds": results["elapsed_seconds"],
            },
            f,
            indent=2,
        )

    logger.info("Neural decision results:")
    for key, value in results.items():
        if isinstance(value, float):
            logger.info("  %s: %.4f", key, value)
    logger.info("Saved model to %s", OUTPUT_DIR)


if __name__ == "__main__":
    main()
