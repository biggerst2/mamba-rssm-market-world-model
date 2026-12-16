"""MWM v2.1 — Comprehensive tests for the decision model.

Tests cover:
    1. Feature assembly produces correct dimensionality (162)
    2. Feature names are unique and complete
    3. Triple-barrier labels are correct for known price paths
    4. Tradability labels correlate with MFE
    5. Threshold declaration is deterministic
    6. Threshold save/load round-trip
    7. LightGBM trains and predicts (on synthetic data)
    8. DecisionOutput has all required fields
    9. CPCV produces correct number of paths (10 for N=5, k=2)
    10. Embargo removes correct samples
    11. PBO computation (known distribution)
    12. DSR computation (known values)
    13. Full pipeline: features -> labels -> train -> predict -> validate
    14. No future information in labels (causality check)
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import pytest

from mwm.decision.features import (
    FeatureAssembler,
    FeatureConfig,
    _extract_top_k_probs,
    _softmax_2d,
)
from mwm.decision.labels import (
    LabelConfig,
    LabelConstructor,
    LabelResult,
    _first_crossing,
    compute_causality_mask,
)
from mwm.decision.model import (
    DecisionModel,
    DecisionModelConfig,
    DecisionOutput,
    HeadConfig,
    prepare_direction_labels,
)
from mwm.decision.thresholds import (
    ThresholdDeclaration,
    ThresholdManager,
    ThresholdValues,
)
from mwm.decision.validation import (
    BHYResult,
    CPCVResult,
    CPCVSplitter,
    ValidationSuite,
    _bhy_adjust,
    _compute_sharpe,
    _expected_max_sr,
)


# ===================================================================
# Fixtures
# ===================================================================

SEED = 42
H_DIM = 256
Z_CAT = 32
Z_CLS = 32
N_PCA = 12
N_CLUSTERS = 10
N_PROBES = 6
EXPECTED_DIM = 162


@pytest.fixture
def rng() -> np.random.RandomState:
    return np.random.RandomState(SEED)


@pytest.fixture
def feature_config() -> FeatureConfig:
    return FeatureConfig(
        h_dim=H_DIM,
        h_projection_dim=64,
        z_categories=Z_CAT,
        z_classes=Z_CLS,
        z_top_k=2,
        n_pca_components=N_PCA,
        n_clusters=N_CLUSTERS,
        n_persistence_windows=3,
        n_probes=N_PROBES,
        context_dim=0,
    )


@pytest.fixture
def assembler(feature_config: FeatureConfig) -> FeatureAssembler:
    return FeatureAssembler(config=feature_config)


@pytest.fixture
def sample_inputs(rng: np.random.RandomState) -> dict:
    """Generate valid sample inputs for feature assembly."""
    return {
        "h_t": rng.randn(H_DIM).astype(np.float64),
        "z_t": rng.randn(Z_CAT, Z_CLS).astype(np.float64),
        "surprise_magnitude": float(rng.rand()),
        "surprise_pca": rng.randn(N_PCA).astype(np.float64),
        "surprise_cluster_probs": _make_probs(rng, N_CLUSTERS),
        "surprise_persistence": rng.rand(3).astype(np.float64),
        "surprise_acceleration": float(rng.randn()),
        "surprise_novelty": float(rng.rand() * 5),
        "probe_surprises": rng.rand(N_PROBES).astype(np.float64),
    }


@pytest.fixture
def label_config() -> LabelConfig:
    return LabelConfig(
        profit_target_ticks=4.0,
        stop_loss_ticks=3.0,
        max_hold_steps=10,
        tick_size=0.25,
        min_mfe_ticks=2.0,
        spread_ticks=0.5,
        fee_ticks=0.1,
    )


def _make_probs(rng: np.random.RandomState, n: int) -> np.ndarray:
    """Create a valid probability vector."""
    raw = rng.rand(n)
    return (raw / raw.sum()).astype(np.float64)


# ===================================================================
# 1. Feature assembly dimensionality
# ===================================================================


class TestFeatureAssembly:
    def test_correct_dimensionality(
        self, assembler: FeatureAssembler, sample_inputs: dict
    ) -> None:
        """Feature vector has exactly 162 dimensions."""
        vec = assembler.assemble(**sample_inputs)
        assert vec.shape == (EXPECTED_DIM,), (
            f"Expected ({EXPECTED_DIM},), got {vec.shape}"
        )

    def test_expected_dim_property(self, feature_config: FeatureConfig) -> None:
        """Config property matches expected total."""
        assert feature_config.expected_dim == EXPECTED_DIM

    def test_feature_names_unique(self, assembler: FeatureAssembler) -> None:
        """All feature names are unique."""
        names = assembler.feature_names
        assert len(names) == len(set(names)), "Duplicate feature names found"

    def test_feature_names_complete(self, assembler: FeatureAssembler) -> None:
        """Feature names count matches expected dim."""
        assert len(assembler.feature_names) == EXPECTED_DIM

    def test_feature_dim_property(self, assembler: FeatureAssembler) -> None:
        """feature_dim property returns correct value."""
        assert assembler.feature_dim == EXPECTED_DIM

    def test_no_nan_in_output(
        self, assembler: FeatureAssembler, sample_inputs: dict
    ) -> None:
        """No NaN values in assembled features."""
        vec = assembler.assemble(**sample_inputs)
        assert not np.any(np.isnan(vec)), "NaN found in feature vector"

    def test_nan_persistence_replaced(
        self, assembler: FeatureAssembler, sample_inputs: dict
    ) -> None:
        """NaN in surprise_persistence is replaced with 0."""
        inputs = dict(sample_inputs)
        inputs["surprise_persistence"] = np.array(
            [np.nan, 1.0, np.nan], dtype=np.float64
        )
        vec = assembler.assemble(**inputs)
        assert not np.any(np.isnan(vec))

    def test_nan_acceleration_replaced(
        self, assembler: FeatureAssembler, sample_inputs: dict
    ) -> None:
        """NaN acceleration is replaced with 0."""
        inputs = dict(sample_inputs)
        inputs["surprise_acceleration"] = float("nan")
        vec = assembler.assemble(**inputs)
        assert not np.any(np.isnan(vec))

    def test_h_projection_with_matrix(
        self, rng: np.random.RandomState, sample_inputs: dict
    ) -> None:
        """H projection with explicit PCA matrix."""
        proj = rng.randn(64, H_DIM).astype(np.float64)
        asm = FeatureAssembler(
            config=FeatureConfig(h_dim=H_DIM, h_projection_dim=64),
            h_projection_matrix=proj,
        )
        vec = asm.assemble(**sample_inputs)
        assert vec.shape == (EXPECTED_DIM,)

    def test_batch_assembly(
        self, assembler: FeatureAssembler, rng: np.random.RandomState
    ) -> None:
        """Batch assembly matches single-sample assembly."""
        n = 16
        h_batch = rng.randn(n, H_DIM)
        z_batch = rng.randn(n, Z_CAT, Z_CLS)
        mag_batch = rng.rand(n)
        pca_batch = rng.randn(n, N_PCA)
        cluster_batch = np.abs(rng.randn(n, N_CLUSTERS))
        cluster_batch /= cluster_batch.sum(axis=1, keepdims=True)
        persist_batch = rng.rand(n, 3)
        accel_batch = rng.randn(n)
        novelty_batch = rng.rand(n) * 5
        probe_batch = rng.rand(n, N_PROBES)

        batch_result = assembler.assemble_batch(
            h_batch, z_batch, mag_batch, pca_batch, cluster_batch,
            persist_batch, accel_batch, novelty_batch, probe_batch,
        )
        assert batch_result.shape == (n, EXPECTED_DIM)

    def test_invalid_h_dim_raises(
        self, assembler: FeatureAssembler, sample_inputs: dict
    ) -> None:
        """Wrong h_t dimension raises ValueError."""
        inputs = dict(sample_inputs)
        inputs["h_t"] = np.zeros(100)
        with pytest.raises(ValueError, match="h_t shape"):
            assembler.assemble(**inputs)

    def test_invalid_z_shape_raises(
        self, assembler: FeatureAssembler, sample_inputs: dict
    ) -> None:
        """Wrong z_t shape raises ValueError."""
        inputs = dict(sample_inputs)
        inputs["z_t"] = np.zeros((10, 10))
        with pytest.raises(ValueError, match="z_t shape"):
            assembler.assemble(**inputs)


# ===================================================================
# 2. Softmax and top-k utilities
# ===================================================================


class TestUtilities:
    def test_softmax_sums_to_one(self) -> None:
        """Row-wise softmax sums to 1."""
        logits = np.random.randn(5, 10)
        probs = _softmax_2d(logits)
        np.testing.assert_allclose(probs.sum(axis=1), 1.0, atol=1e-7)

    def test_softmax_non_negative(self) -> None:
        """Softmax outputs are non-negative."""
        logits = np.random.randn(5, 10)
        probs = _softmax_2d(logits)
        assert np.all(probs >= 0)

    def test_top_k_shape(self) -> None:
        """Top-k extraction has correct shape."""
        probs = _softmax_2d(np.random.randn(32, 32))
        top_k = _extract_top_k_probs(probs, k=2)
        assert top_k.shape == (64,)

    def test_top_k_descending(self) -> None:
        """Top-k values are in descending order within each category."""
        probs = _softmax_2d(np.random.randn(4, 8))
        top_k = _extract_top_k_probs(probs, k=3)
        for cat in range(4):
            vals = top_k[cat * 3 : (cat + 1) * 3]
            assert vals[0] >= vals[1] >= vals[2]


# ===================================================================
# 3. Triple-barrier labels
# ===================================================================


class TestTripleBarrierLabels:
    def test_clear_upward_move(self, label_config: LabelConfig) -> None:
        """Strong upward move hits profit target."""
        # Price rises by 4 ticks (1.0 in price) immediately
        prices = np.array([100.0, 100.25, 100.50, 100.75, 101.0, 101.25,
                           101.50, 101.75, 102.0, 102.25, 102.50, 103.0])
        lc = LabelConstructor(label_config)
        result = lc.compute(prices)
        # First sample should hit PT (4 ticks = 1.0 in price)
        assert result.direction[0] == 1

    def test_clear_downward_move(self, label_config: LabelConfig) -> None:
        """Strong downward move hits stop loss."""
        # Price drops by 3 ticks (0.75 in price)
        prices = np.array([100.0, 99.75, 99.50, 99.25, 99.0, 98.75,
                           98.50, 98.25, 98.0, 97.75, 97.50, 97.25])
        lc = LabelConstructor(label_config)
        result = lc.compute(prices)
        assert result.direction[0] == -1

    def test_timeout(self, label_config: LabelConfig) -> None:
        """Flat price path times out."""
        prices = np.full(20, 100.0)
        lc = LabelConstructor(label_config)
        result = lc.compute(prices)
        assert result.direction[0] == 0

    def test_label_length_matches_input(
        self, label_config: LabelConfig
    ) -> None:
        """Labels have same length as input prices."""
        prices = np.linspace(100, 102, 100)
        lc = LabelConstructor(label_config)
        result = lc.compute(prices)
        assert len(result.direction) == 100
        assert len(result.magnitude) == 100
        assert len(result.exit_step) == 100
        assert len(result.mfe) == 100
        assert len(result.mae) == 100
        assert len(result.tradability) == 100
        assert len(result.confidence_target) == 100

    def test_direction_values_valid(self, label_config: LabelConfig) -> None:
        """Direction labels are only {-1, 0, +1}."""
        rng = np.random.RandomState(42)
        prices = 100 + np.cumsum(rng.randn(500) * 0.1)
        lc = LabelConstructor(label_config)
        result = lc.compute(prices)
        assert set(np.unique(result.direction)).issubset({-1, 0, 1})

    def test_tradability_correlates_with_mfe(
        self, label_config: LabelConfig
    ) -> None:
        """Tradable samples have higher MFE on average."""
        rng = np.random.RandomState(42)
        prices = 100 + np.cumsum(rng.randn(1000) * 0.5)
        lc = LabelConstructor(label_config)
        result = lc.compute(prices)

        tradable = result.tradability == 1
        not_tradable = result.tradability == 0

        if np.any(tradable) and np.any(not_tradable):
            mean_mfe_tradable = np.mean(result.mfe[tradable])
            mean_mfe_not = np.mean(result.mfe[not_tradable])
            # Tradable should have higher MFE (or equal in degenerate cases)
            assert mean_mfe_tradable >= mean_mfe_not - 0.5  # small tolerance

    def test_confidence_target_consistency(
        self, label_config: LabelConfig
    ) -> None:
        """Confidence target matches direction vs displacement sign."""
        rng = np.random.RandomState(42)
        prices = 100 + np.cumsum(rng.randn(500) * 0.5)
        lc = LabelConstructor(label_config)
        result = lc.compute(prices)

        for i in range(len(result.direction)):
            if result.direction[i] != 0:
                dir_sign = result.direction[i]
                mag_sign = np.sign(result.magnitude[i])
                expected_conf = int(dir_sign == mag_sign)
                assert result.confidence_target[i] == expected_conf, (
                    f"Mismatch at {i}: dir={dir_sign}, mag_sign={mag_sign}"
                )


# ===================================================================
# 4. First crossing utility
# ===================================================================


class TestFirstCrossing:
    def test_immediate_crossing(self) -> None:
        assert _first_crossing(np.array([5.0, 3.0, 1.0]), 4.0) == 0

    def test_later_crossing(self) -> None:
        assert _first_crossing(np.array([1.0, 3.0, 5.0]), 4.0) == 2

    def test_no_crossing(self) -> None:
        assert _first_crossing(np.array([1.0, 2.0, 3.0]), 10.0) == -1

    def test_exact_crossing(self) -> None:
        assert _first_crossing(np.array([1.0, 4.0, 5.0]), 4.0) == 1

    def test_empty_array(self) -> None:
        assert _first_crossing(np.array([]), 1.0) == -1


# ===================================================================
# 5. Causality mask
# ===================================================================


class TestCausalityMask:
    def test_last_samples_masked(self) -> None:
        """Last max_hold_steps samples are masked out."""
        labels = LabelResult(
            direction=np.zeros(100, dtype=np.int8),
            magnitude=np.zeros(100),
            exit_step=np.zeros(100, dtype=np.int64),
            mfe=np.zeros(100),
            mae=np.zeros(100),
            tradability=np.zeros(100, dtype=np.int8),
            confidence_target=np.zeros(100, dtype=np.int8),
        )
        mask = compute_causality_mask(labels, max_hold_steps=10)
        assert mask.sum() == 90
        assert np.all(mask[:90])
        assert not np.any(mask[90:])

    def test_no_future_leakage(self, label_config: LabelConfig) -> None:
        """Labels for sample i only depend on prices at i and after."""
        rng = np.random.RandomState(42)
        prices = 100 + np.cumsum(rng.randn(200) * 0.3)
        lc = LabelConstructor(label_config)
        result = lc.compute(prices)

        # Modifying prices before index i should not change label at i
        test_idx = 50
        prices_modified = prices.copy()
        prices_modified[:test_idx] = 200.0  # Change distant past
        result_modified = lc.compute(prices_modified)

        # Labels at test_idx should be the same (both depend on prices[test_idx:])
        assert result.direction[test_idx] == result_modified.direction[test_idx]
        np.testing.assert_allclose(
            result.magnitude[test_idx],
            result_modified.magnitude[test_idx],
        )


# ===================================================================
# 6. Threshold declaration
# ===================================================================


class TestThresholds:
    def test_declaration_deterministic(self) -> None:
        """Same data produces same thresholds."""
        rng = np.random.RandomState(42)
        n = 1000
        conf = rng.rand(n)
        trad = rng.rand(n)
        novelty = rng.rand(n) * 5
        surprise = rng.rand(n) * 3

        mgr1 = ThresholdManager()
        cfg1 = mgr1.declare(conf, trad, novelty, surprise)

        mgr2 = ThresholdManager()
        cfg2 = mgr2.declare(conf, trad, novelty, surprise)

        assert cfg1.values.confidence == cfg2.values.confidence
        assert cfg1.values.tradability == cfg2.values.tradability
        assert cfg1.values.novelty == cfg2.values.novelty

    def test_save_load_roundtrip(self) -> None:
        """Threshold config survives save/load."""
        rng = np.random.RandomState(42)
        n = 1000

        mgr = ThresholdManager()
        mgr.declare(rng.rand(n), rng.rand(n), rng.rand(n) * 5, rng.rand(n) * 3)

        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "thresholds.json"
            mgr.save(path)

            loaded = ThresholdManager.load(path)
            assert loaded.values.confidence == mgr.values.confidence
            assert loaded.values.tradability == mgr.values.tradability
            assert loaded.values.novelty == mgr.values.novelty

    def test_hash_verification_passes(self) -> None:
        """Clean config passes hash verification."""
        rng = np.random.RandomState(42)
        mgr = ThresholdManager()
        mgr.declare(rng.rand(100), rng.rand(100), rng.rand(100), rng.rand(100))

        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "thresholds.json"
            mgr.save(path)
            loaded = ThresholdManager.load(path)
            assert loaded.verify_hash()

    def test_apply_thresholds(self) -> None:
        """Threshold application correctly gates predictions."""
        mgr = ThresholdManager()
        rng = np.random.RandomState(42)
        mgr.declare(rng.rand(100), rng.rand(100), rng.rand(100) * 5, rng.rand(100))

        # High confidence, high tradability, low novelty -> should trade
        should_trade = mgr.apply(
            confidence_scores=np.array([0.9]),
            tradability_scores=np.array([0.9]),
            novelty_scores=np.array([0.1]),
        )
        assert should_trade[0] == True

    def test_percentile_meaning(self) -> None:
        """Threshold at 50th percentile rejects ~50% of samples."""
        rng = np.random.RandomState(42)
        n = 10000
        scores = rng.rand(n)

        decl = ThresholdDeclaration(confidence_percentile=50.0)
        mgr = ThresholdManager(decl)
        mgr.declare(scores, scores, scores * 5, scores * 3)

        above = np.sum(scores >= mgr.values.confidence) / n
        assert 0.45 < above < 0.55  # ~50% should be above the median


# ===================================================================
# 7. LightGBM training
# ===================================================================


class TestDecisionModel:
    def _make_synthetic_data(
        self, rng: np.random.RandomState, n: int = 1000, d: int = EXPECTED_DIM
    ) -> tuple:
        """Create synthetic features and labels."""
        features = rng.randn(n, d).astype(np.float64)

        # Create labels with some signal
        signal = features[:, 0] + 0.5 * features[:, 1]
        direction = (signal > 0).astype(np.float64)
        magnitude = np.abs(signal) + rng.rand(n) * 0.5
        confidence = np.clip(0.5 + 0.3 * signal / (np.abs(signal).max() + 1e-8), 0, 1)
        tradability = (magnitude > np.median(magnitude)).astype(np.float64)
        abstention = (np.abs(signal) < np.percentile(np.abs(signal), 20)).astype(np.float64)

        labels = {
            "direction": direction,
            "magnitude": magnitude,
            "confidence": confidence,
            "tradability": tradability,
            "abstention": abstention,
        }
        return features, labels

    def test_train_and_predict(self, rng: np.random.RandomState) -> None:
        """Model trains and produces valid predictions."""
        features, labels = self._make_synthetic_data(rng)

        config = DecisionModelConfig()
        # Reduce estimators for test speed
        for head_name in DecisionModel.HEAD_NAMES:
            hc = getattr(config, head_name)
            hc.n_estimators = 20
            hc.early_stopping_rounds = 5

        model = DecisionModel(config)
        metrics = model.train(
            features[:800], {k: v[:800] for k, v in labels.items()},
            features[800:], {k: v[800:] for k, v in labels.items()},
        )

        assert model.is_trained
        assert len(metrics) == 5

        outputs = model.predict(features[:10])
        assert len(outputs) == 10

    def test_decision_output_fields(self, rng: np.random.RandomState) -> None:
        """DecisionOutput has all required fields."""
        features, labels = self._make_synthetic_data(rng, n=200)

        config = DecisionModelConfig()
        for hn in DecisionModel.HEAD_NAMES:
            getattr(config, hn).n_estimators = 10

        model = DecisionModel(config)
        model.train(features[:150], {k: v[:150] for k, v in labels.items()})

        outputs = model.predict(features[150:])
        out = outputs[0]

        assert isinstance(out, DecisionOutput)
        assert out.direction in (1, -1)
        assert out.magnitude >= 0.0
        assert 0.0 <= out.confidence <= 1.0
        assert 0.0 <= out.tradability <= 1.0
        assert isinstance(out.abstention, bool)
        assert "direction" in out.raw_scores
        assert "magnitude" in out.raw_scores
        assert "confidence" in out.raw_scores
        assert "tradability" in out.raw_scores
        assert "abstention" in out.raw_scores

    def test_parameter_counts_reasonable(
        self, rng: np.random.RandomState
    ) -> None:
        """Parameter counts are within expected range."""
        features, labels = self._make_synthetic_data(rng, n=500)

        config = DecisionModelConfig()
        for hn in DecisionModel.HEAD_NAMES:
            hc = getattr(config, hn)
            hc.n_estimators = 50
            hc.num_leaves = 31

        model = DecisionModel(config)
        model.train(features, labels)

        counts = model.count_parameters()
        for hn in DecisionModel.HEAD_NAMES:
            # Each tree has up to 31 leaves, 50 trees -> up to 1550 params
            assert counts[hn] <= 50 * 31, (
                f"Head {hn} has {counts[hn]} params, expected <= {50 * 31}"
            )
        # Total should be well under 10K per head
        assert counts["total"] <= 50 * 31 * 5

    def test_save_load_roundtrip(self, rng: np.random.RandomState) -> None:
        """Model survives save/load."""
        features, labels = self._make_synthetic_data(rng, n=300)

        config = DecisionModelConfig()
        for hn in DecisionModel.HEAD_NAMES:
            getattr(config, hn).n_estimators = 10

        model = DecisionModel(config)
        model.train(features[:200], {k: v[:200] for k, v in labels.items()})
        preds_before = model.predict_raw(features[200:])

        with tempfile.TemporaryDirectory() as tmpdir:
            model.save(tmpdir)

            loaded = DecisionModel()
            loaded.load(tmpdir)
            preds_after = loaded.predict_raw(features[200:])

        for name in DecisionModel.HEAD_NAMES:
            np.testing.assert_allclose(
                preds_before[name], preds_after[name], atol=1e-6,
                err_msg=f"Head {name} predictions changed after load",
            )

    def test_feature_importance(self, rng: np.random.RandomState) -> None:
        """Feature importance is non-empty for trained heads."""
        features, labels = self._make_synthetic_data(rng, n=300)

        config = DecisionModelConfig()
        for hn in DecisionModel.HEAD_NAMES:
            getattr(config, hn).n_estimators = 10

        model = DecisionModel(config)
        model.train(features, labels)

        importance = model.feature_importance()
        assert len(importance) == 5
        for name, imp in importance.items():
            assert len(imp) > 0

    def test_predict_raw(self, rng: np.random.RandomState) -> None:
        """predict_raw returns dict of arrays."""
        features, labels = self._make_synthetic_data(rng, n=300)
        config = DecisionModelConfig()
        for hn in DecisionModel.HEAD_NAMES:
            getattr(config, hn).n_estimators = 10
        model = DecisionModel(config)
        model.train(features[:200], {k: v[:200] for k, v in labels.items()})

        raw = model.predict_raw(features[200:])
        assert set(raw.keys()) == set(DecisionModel.HEAD_NAMES)
        for name, arr in raw.items():
            assert arr.shape == (100,), f"{name}: {arr.shape}"


# ===================================================================
# 8. Direction label preparation
# ===================================================================


class TestDirectionLabelPrep:
    def test_filters_timeout(self) -> None:
        """Timeout samples (0) are excluded."""
        labels = np.array([1, -1, 0, 1, 0, -1], dtype=np.int8)
        mask, binary = prepare_direction_labels(labels)
        assert mask.sum() == 4
        np.testing.assert_array_equal(binary, [1, 0, 1, 0])

    def test_mapping(self) -> None:
        """Correct mapping: +1 -> 1, -1 -> 0."""
        labels = np.array([1, -1, 1, 1, -1], dtype=np.int8)
        mask, binary = prepare_direction_labels(labels)
        np.testing.assert_array_equal(binary, [1, 0, 1, 1, 0])

    def test_all_timeout(self) -> None:
        """All-timeout input produces empty output."""
        labels = np.zeros(10, dtype=np.int8)
        mask, binary = prepare_direction_labels(labels)
        assert mask.sum() == 0
        assert len(binary) == 0


# ===================================================================
# 9. CPCV
# ===================================================================


class TestCPCV:
    def test_correct_number_of_paths(self) -> None:
        """N=5, k=2 produces C(5,2) = 10 paths with enough data."""
        splitter = CPCVSplitter(
            n_groups=5, k_test=2, embargo_samples=0, purge_samples=0
        )
        assert splitter.n_splits == 10
        # Use enough samples so no group becomes empty after purge
        splits = splitter.split(10000)
        assert len(splits) == 10

    def test_no_train_test_overlap(self) -> None:
        """Train and test indices never overlap."""
        splitter = CPCVSplitter(
            n_groups=5, k_test=2, embargo_samples=0, purge_samples=0
        )
        for train_idx, test_idx in splitter.split(1000):
            overlap = set(train_idx) & set(test_idx)
            assert len(overlap) == 0, f"Overlap: {overlap}"

    def test_embargo_removes_samples(self) -> None:
        """Embargo creates a gap between train and test."""
        splitter_no_embargo = CPCVSplitter(
            n_groups=5, k_test=2, embargo_samples=0, purge_samples=0
        )
        splitter_with_embargo = CPCVSplitter(
            n_groups=5, k_test=2, embargo_samples=50, purge_samples=0
        )

        splits_no = splitter_no_embargo.split(1000)
        splits_with = splitter_with_embargo.split(1000)

        # With embargo, train sets should be smaller
        for (train_no, _), (train_with, _) in zip(splits_no, splits_with):
            assert len(train_with) <= len(train_no)

    def test_purge_removes_samples(self) -> None:
        """Purging removes train samples near test boundaries."""
        splitter_no_purge = CPCVSplitter(
            n_groups=5, k_test=2, embargo_samples=0, purge_samples=0
        )
        splitter_with_purge = CPCVSplitter(
            n_groups=5, k_test=2, embargo_samples=0, purge_samples=50
        )

        splits_no = splitter_no_purge.split(1000)
        splits_with = splitter_with_purge.split(1000)

        for (train_no, _), (train_with, _) in zip(splits_no, splits_with):
            assert len(train_with) <= len(train_no)

    def test_all_samples_covered(self) -> None:
        """Every sample appears in at least one test set."""
        splitter = CPCVSplitter(
            n_groups=5, k_test=2, embargo_samples=0, purge_samples=0
        )
        all_test = set()
        for _, test_idx in splitter.split(1000):
            all_test.update(test_idx)
        assert len(all_test) == 1000

    def test_invalid_k_test(self) -> None:
        """k_test >= n_groups raises ValueError."""
        with pytest.raises(ValueError):
            CPCVSplitter(n_groups=5, k_test=5)


# ===================================================================
# 10. BHY correction
# ===================================================================


class TestBHY:
    def test_adjustment_increases_p_values(self) -> None:
        """BHY adjustment always increases (or keeps equal) p-values."""
        p_vals = [0.01, 0.03, 0.05, 0.10, 0.50]
        adjusted = _bhy_adjust(p_vals)
        for orig, adj in zip(p_vals, adjusted):
            assert adj >= orig - 1e-10

    def test_monotonicity(self) -> None:
        """Adjusted p-values respect monotonicity constraint."""
        p_vals = [0.001, 0.01, 0.05, 0.1, 0.5]
        adjusted = _bhy_adjust(p_vals)
        sorted_adj = sorted(adjusted)
        for a, b in zip(sorted_adj[:-1], sorted_adj[1:]):
            assert a <= b + 1e-10

    def test_clipping(self) -> None:
        """All adjusted p-values are in [0, 1]."""
        p_vals = [0.0001, 0.001, 0.01, 0.1]
        adjusted = _bhy_adjust(p_vals)
        for p in adjusted:
            assert 0.0 <= p <= 1.0

    def test_empty_input(self) -> None:
        """Empty input returns empty output."""
        assert _bhy_adjust([]) == []

    def test_suite_bhy(self) -> None:
        """ValidationSuite BHY with known values."""
        suite = ValidationSuite(bhy_t_threshold=3.18)

        # Very weak Sharpe ratios -> should fail
        weak_sharpes = [0.1, 0.05, -0.1, 0.2, 0.0]
        result = suite.compute_bhy(weak_sharpes)
        assert isinstance(result, BHYResult)
        # These are too weak to pass t > 3.18
        assert result.n_significant == 0
        assert not result.passes


# ===================================================================
# 11. PBO
# ===================================================================


class TestPBO:
    def test_random_strategies_high_pbo(self) -> None:
        """Random strategies should have PBO close to 0.5."""
        rng = np.random.RandomState(42)
        # 20 random strategies, 16 sub-periods
        sub_period_returns = rng.randn(20, 16) * 0.01

        suite = ValidationSuite(pbo_n_sub_periods=16, max_pbo=0.25)
        pbo = suite.compute_pbo(sub_period_returns)

        # Random strategies: PBO should be around 0.5
        assert 0.2 < pbo < 0.8

    def test_perfect_strategy_low_pbo(self) -> None:
        """Strategy that always wins has low PBO."""
        rng = np.random.RandomState(42)
        n_strats, n_periods = 10, 16
        sub_period_returns = rng.randn(n_strats, n_periods) * 0.01
        # Make strategy 0 always positive
        sub_period_returns[0] = np.abs(sub_period_returns[0]) + 0.1

        suite = ValidationSuite()
        pbo = suite.compute_pbo(sub_period_returns)
        # Should be lower than random (strategy 0 is consistently best)
        assert pbo < 0.6

    def test_too_few_sub_periods(self) -> None:
        """Too few sub-periods returns PBO=1.0."""
        suite = ValidationSuite()
        pbo = suite.compute_pbo(np.random.randn(5, 2))
        assert pbo == 1.0


# ===================================================================
# 12. DSR
# ===================================================================


class TestDSR:
    def test_single_trial(self) -> None:
        """Single trial: DSR should be high for good Sharpe."""
        suite = ValidationSuite()
        dsr = suite.compute_dsr(
            observed_sharpe=2.0,
            n_trials=1,
            mean_sharpe=0.0,
            std_sharpe=1.0,
            n_observations=252,
        )
        assert dsr > 0.5

    def test_many_trials_reduces_dsr(self) -> None:
        """More trials reduce DSR (higher bar for significance)."""
        suite = ValidationSuite()
        dsr_few = suite.compute_dsr(
            observed_sharpe=1.5,
            n_trials=2,
            n_observations=252,
        )
        dsr_many = suite.compute_dsr(
            observed_sharpe=1.5,
            n_trials=100,
            n_observations=252,
        )
        assert dsr_few > dsr_many

    def test_expected_max_sr(self) -> None:
        """Expected max SR increases with number of trials."""
        e1 = _expected_max_sr(1)
        e10 = _expected_max_sr(10)
        e100 = _expected_max_sr(100)
        assert e1 < e10 < e100

    def test_zero_trials(self) -> None:
        """Zero trials returns 0."""
        suite = ValidationSuite()
        assert suite.compute_dsr(1.0, n_trials=0) == 0.0


# ===================================================================
# 13. Sharpe ratio
# ===================================================================


class TestSharpe:
    def test_positive_returns(self) -> None:
        """Positive returns produce positive Sharpe."""
        returns = np.array([0.01, 0.02, 0.01, 0.015, 0.01])
        sr = _compute_sharpe(returns)
        assert sr > 0

    def test_zero_variance(self) -> None:
        """Constant returns produce zero Sharpe."""
        returns = np.full(100, 0.01)
        sr = _compute_sharpe(returns)
        assert sr == 0.0

    def test_empty_returns(self) -> None:
        """Single return produces zero Sharpe."""
        sr = _compute_sharpe(np.array([0.01]))
        assert sr == 0.0


# ===================================================================
# 14. Full pipeline integration
# ===================================================================


class TestFullPipeline:
    def test_features_to_labels_to_train_to_predict(self) -> None:
        """Complete pipeline: assemble -> label -> train -> predict."""
        rng = np.random.RandomState(42)

        # 1. Create synthetic features
        config = FeatureConfig()
        assembler = FeatureAssembler(config=config)
        n_samples = 500

        h_batch = rng.randn(n_samples, H_DIM)
        z_batch = rng.randn(n_samples, Z_CAT, Z_CLS)
        mag_batch = rng.rand(n_samples)
        pca_batch = rng.randn(n_samples, N_PCA)
        cluster_batch = np.abs(rng.randn(n_samples, N_CLUSTERS))
        cluster_batch /= cluster_batch.sum(axis=1, keepdims=True)
        persist_batch = rng.rand(n_samples, 3)
        accel_batch = rng.randn(n_samples)
        novelty_batch = rng.rand(n_samples) * 5
        probe_batch = rng.rand(n_samples, N_PROBES)

        features = assembler.assemble_batch(
            h_batch, z_batch, mag_batch, pca_batch, cluster_batch,
            persist_batch, accel_batch, novelty_batch, probe_batch,
        )
        assert features.shape == (n_samples, EXPECTED_DIM)

        # 2. Create synthetic prices and labels
        mid_prices = 100 + np.cumsum(rng.randn(n_samples + 50) * 0.3)
        label_config = LabelConfig(max_hold_steps=20, tick_size=0.25)
        label_result = LabelConstructor(label_config).compute(mid_prices)

        # Trim to match feature count
        direction = label_result.direction[:n_samples]
        magnitude_labels = np.abs(label_result.magnitude[:n_samples])
        tradability = label_result.tradability[:n_samples].astype(np.float64)
        confidence = label_result.confidence_target[:n_samples].astype(np.float64)
        abstention = np.zeros(n_samples, dtype=np.float64)

        # 3. Prepare direction labels
        dir_mask, dir_binary = prepare_direction_labels(direction)

        # 4. Train model
        model_config = DecisionModelConfig(
            feature_names=assembler.feature_names,
        )
        for hn in DecisionModel.HEAD_NAMES:
            hc = getattr(model_config, hn)
            hc.n_estimators = 15
            hc.early_stopping_rounds = 5

        model = DecisionModel(model_config)

        # Train direction on filtered data
        model._train_head(
            "direction", model_config.direction,
            features[dir_mask], dir_binary,
            None, None,
        )

        # Train other heads on full data (include all non-direction heads)
        # Ensure abstention has some variance
        abstention_with_signal = (rng.rand(n_samples) > 0.7).astype(np.float64)
        other_labels = {
            "magnitude": magnitude_labels,
            "confidence": confidence,
            "tradability": tradability,
            "abstention": abstention_with_signal,
        }
        model.train(features, other_labels)

        # 5. Predict
        outputs = model.predict(features[:5])
        assert len(outputs) == 5
        for out in outputs:
            assert isinstance(out, DecisionOutput)
            assert out.direction in (1, -1)

    def test_validation_pipeline(self) -> None:
        """CPCV splitter integrates with validation suite."""
        suite = ValidationSuite(
            cpcv_n_groups=5,
            cpcv_k_test=2,
            embargo_minutes=0,  # zero for testing speed
            cadence_seconds=1.0,
            purge_multiplier=0,
            max_hold_steps=10,
        )

        splitter = CPCVSplitter(
            n_groups=5, k_test=2,
            embargo_samples=0, purge_samples=0,
        )
        splits = splitter.split(10000)
        assert len(splits) == 10

        # Verify expected number of paths
        assert suite.cpcv_n_groups == 5
        assert suite.cpcv_k_test == 2
