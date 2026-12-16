"""Tests for the neural decision backend."""

from __future__ import annotations

import tempfile

import numpy as np
import torch

from mwm.decision.neural_model import (
    NeuralDecisionModel,
    NeuralDecisionModelConfig,
)


def _make_dataset(n: int = 256, d: int = 12, seed: int = 42):
    rng = np.random.RandomState(seed)
    features = rng.randn(n, d).astype(np.float32)
    signal = features[:, 0] - 0.8 * features[:, 1] + 0.4 * features[:, 2]
    returns = signal + 0.1 * rng.randn(n).astype(np.float32)
    magnitude = np.abs(returns).astype(np.float32)
    return features, {
        "direction": (returns > 0).astype(np.float32),
        "magnitude": magnitude,
        "tradability": (magnitude > 0.35).astype(np.float32),
        "utility": (magnitude - 0.20).astype(np.float32),
    }


def test_neural_decision_fit_predict_and_reload():
    torch.set_num_threads(1)
    features, labels = _make_dataset()
    split = 192
    config = NeuralDecisionModelConfig(
        input_dim=features.shape[1],
        hidden_dims=[32, 16],
        dropout=0.0,
        feature_names=[f"f_{i}" for i in range(features.shape[1])],
    )
    model = NeuralDecisionModel(config)
    fit_info = model.fit(
        features[:split],
        {k: v[:split] for k, v in labels.items()},
        val_features=features[split:],
        val_labels={k: v[split:] for k, v in labels.items()},
        batch_size=64,
        max_epochs=6,
        patience=3,
        learning_rate=1e-2,
    )

    assert model.is_trained
    assert fit_info["epochs_trained"] >= 1

    raw = model.predict_raw(features[split:])
    outputs = model.predict(features[split:])
    assert set(raw.keys()) == {
        "direction",
        "magnitude",
        "confidence",
        "tradability",
        "abstention",
        "utility",
    }
    assert len(outputs) == len(features[split:])
    assert all(0.0 <= value <= 1.0 for value in raw["confidence"])
    assert model.count_parameters()["total"] > 0

    with tempfile.TemporaryDirectory() as tmpdir:
        model.save(tmpdir)
        loaded = NeuralDecisionModel()
        loaded.load(tmpdir)
        raw_loaded = loaded.predict_raw(features[split:])
        assert np.allclose(raw["direction"], raw_loaded["direction"], atol=1e-5)
        assert np.allclose(raw["utility"], raw_loaded["utility"], atol=1e-5)
