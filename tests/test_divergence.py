"""MWM v2.1 — Comprehensive tests for the divergence engine and probes.

Tests cover:
    1. Surprise computation correctness (raw and normalized)
    2. PCA projection correctness
    3. Cluster soft assignment sums to 1
    4. Mahalanobis distance computation
    5. Probe training + prediction
    6. Probe divergence computation
    7. Signal rolling statistics (persistence, acceleration)
    8. DivergenceResult.to_feature_vector() dimensionality
    9. Full pipeline: imagination -> reality -> both channels -> feature vector
    10. Edge cases: zero std, single-element windows, NaN handling
    11. SurpriseDecomposer fit + save/load round-trip
    12. Warmup behavior
    13. ProbeBank save/load round-trip
    14. PCA entropy computation
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import pytest

from mwm.engine.divergence import DivergenceEngine, DivergenceResult, _STD_EPS
from mwm.engine.probes import LinearProbe, ProbeBank, ProbeDeviation, ProbeTrainer
from mwm.engine.signals import SignalAggregator, SignalSnapshot
from mwm.engine.surprise import SurpriseDecomposer


# ===================================================================
# Fixtures
# ===================================================================

REPR_DIM = 128
N_COMPONENTS = 12
N_CLUSTERS = 10
SEED = 42


@pytest.fixture
def rng() -> np.random.RandomState:
    return np.random.RandomState(SEED)


@pytest.fixture
def pca_components(rng: np.random.RandomState) -> np.ndarray:
    """Random orthonormal PCA components (K, d)."""
    # Generate random matrix and orthogonalize
    raw = rng.randn(REPR_DIM, REPR_DIM)
    Q, _ = np.linalg.qr(raw)
    return Q[:N_COMPONENTS]  # (K, d)


@pytest.fixture
def cluster_centers(rng: np.random.RandomState) -> np.ndarray:
    """Random cluster centers (n_clusters, d)."""
    return rng.randn(N_CLUSTERS, REPR_DIM) * 0.5


@pytest.fixture
def baseline_cov_inv(rng: np.random.RandomState) -> np.ndarray:
    """Inverse of a random positive definite covariance matrix."""
    A = rng.randn(REPR_DIM, REPR_DIM) * 0.1
    cov = A.T @ A + np.eye(REPR_DIM) * 0.1
    return np.linalg.inv(cov)


@pytest.fixture
def baseline_mean(rng: np.random.RandomState) -> np.ndarray:
    return rng.randn(REPR_DIM) * 0.01


@pytest.fixture
def engine(
    pca_components: np.ndarray,
    cluster_centers: np.ndarray,
    baseline_cov_inv: np.ndarray,
    baseline_mean: np.ndarray,
) -> DivergenceEngine:
    return DivergenceEngine(
        pca_components=pca_components,
        cluster_centers=cluster_centers,
        baseline_cov_inv=baseline_cov_inv,
        baseline_mean=baseline_mean,
    )


# ===================================================================
# 1. Surprise computation correctness
# ===================================================================


class TestSurpriseComputation:
    def test_raw_surprise(self, engine: DivergenceEngine, rng: np.random.RandomState):
        pred_mean = rng.randn(REPR_DIM)
        pred_std = np.abs(rng.randn(REPR_DIM)) + 0.1
        actual = rng.randn(REPR_DIM)

        result = engine.compute(pred_mean, pred_std, actual)

        expected_raw = actual - pred_mean
        np.testing.assert_allclose(result.surprise_raw, expected_raw, atol=1e-12)

    def test_z_score_normalization(self, engine: DivergenceEngine, rng: np.random.RandomState):
        pred_mean = rng.randn(REPR_DIM)
        pred_std = np.abs(rng.randn(REPR_DIM)) + 0.1
        actual = rng.randn(REPR_DIM)

        result = engine.compute(pred_mean, pred_std, actual)

        expected_z = (actual - pred_mean) / np.maximum(pred_std, _STD_EPS)
        np.testing.assert_allclose(result.surprise_z, expected_z, atol=1e-12)

    def test_magnitude_is_l2_norm(self, engine: DivergenceEngine, rng: np.random.RandomState):
        pred_mean = rng.randn(REPR_DIM)
        pred_std = np.abs(rng.randn(REPR_DIM)) + 0.1
        actual = rng.randn(REPR_DIM)

        result = engine.compute(pred_mean, pred_std, actual)

        expected_mag = np.linalg.norm(result.surprise_z)
        assert abs(result.surprise_magnitude - expected_mag) < 1e-10

    def test_zero_surprise(self, engine: DivergenceEngine):
        """When actual == predicted_mean, surprise should be zero."""
        v = np.ones(REPR_DIM)
        std = np.ones(REPR_DIM)

        result = engine.compute(v, std, v)

        np.testing.assert_allclose(result.surprise_raw, 0.0, atol=1e-12)
        np.testing.assert_allclose(result.surprise_z, 0.0, atol=1e-12)
        assert result.surprise_magnitude < 1e-10


# ===================================================================
# 2. PCA projection
# ===================================================================


class TestPCAProjection:
    def test_projection_shape(self, engine: DivergenceEngine, rng: np.random.RandomState):
        pred_mean = rng.randn(REPR_DIM)
        pred_std = np.ones(REPR_DIM)
        actual = rng.randn(REPR_DIM)

        result = engine.compute(pred_mean, pred_std, actual)
        assert result.surprise_pca.shape == (N_COMPONENTS,)

    def test_projection_correctness(
        self,
        engine: DivergenceEngine,
        pca_components: np.ndarray,
        rng: np.random.RandomState,
    ):
        pred_mean = np.zeros(REPR_DIM)
        pred_std = np.ones(REPR_DIM)
        actual = rng.randn(REPR_DIM)

        result = engine.compute(pred_mean, pred_std, actual)

        # With std=1, surprise_z = actual - pred_mean = actual
        expected_pca = pca_components @ actual
        np.testing.assert_allclose(result.surprise_pca, expected_pca, atol=1e-10)

    def test_orthogonal_components_preserve_norm(
        self, pca_components: np.ndarray, rng: np.random.RandomState
    ):
        """PCA projection with orthonormal components: ||proj||^2 <= ||input||^2."""
        v = rng.randn(REPR_DIM)
        proj = pca_components @ v
        assert np.linalg.norm(proj) <= np.linalg.norm(v) + 1e-10


# ===================================================================
# 3. Cluster soft assignment
# ===================================================================


class TestClusterAssignment:
    def test_sums_to_one(self, engine: DivergenceEngine, rng: np.random.RandomState):
        pred_mean = rng.randn(REPR_DIM)
        pred_std = np.ones(REPR_DIM)
        actual = rng.randn(REPR_DIM)

        result = engine.compute(pred_mean, pred_std, actual)

        assert result.surprise_cluster_probs.shape == (N_CLUSTERS,)
        assert abs(np.sum(result.surprise_cluster_probs) - 1.0) < 1e-10

    def test_all_nonnegative(self, engine: DivergenceEngine, rng: np.random.RandomState):
        pred_mean = rng.randn(REPR_DIM)
        pred_std = np.ones(REPR_DIM)
        actual = rng.randn(REPR_DIM)

        result = engine.compute(pred_mean, pred_std, actual)
        assert np.all(result.surprise_cluster_probs >= 0.0)

    def test_nearest_cluster_gets_highest_prob(
        self,
        pca_components: np.ndarray,
        baseline_cov_inv: np.ndarray,
        baseline_mean: np.ndarray,
    ):
        """A point exactly at a cluster center should get highest prob for that cluster."""
        centers = np.eye(N_CLUSTERS, REPR_DIM) * 10.0  # well-separated
        engine = DivergenceEngine(
            pca_components=pca_components,
            cluster_centers=centers,
            baseline_cov_inv=baseline_cov_inv,
            baseline_mean=baseline_mean,
            cluster_temperature=0.1,  # sharp
        )

        # Place surprise_z exactly at cluster 3
        pred_mean = np.zeros(REPR_DIM)
        pred_std = np.ones(REPR_DIM)
        actual = centers[3].copy()

        result = engine.compute(pred_mean, pred_std, actual)
        assert np.argmax(result.surprise_cluster_probs) == 3


# ===================================================================
# 4. Mahalanobis distance
# ===================================================================


class TestMahalanobis:
    def test_zero_at_mean(self, engine: DivergenceEngine, baseline_mean: np.ndarray):
        """Mahalanobis distance should be ~0 when surprise_z == baseline_mean."""
        pred_mean = np.zeros(REPR_DIM)
        pred_std = np.ones(REPR_DIM)
        actual = baseline_mean.copy()

        result = engine.compute(pred_mean, pred_std, actual)
        assert result.surprise_novelty < 1e-6

    def test_positive(self, engine: DivergenceEngine, rng: np.random.RandomState):
        pred_mean = rng.randn(REPR_DIM)
        pred_std = np.ones(REPR_DIM)
        actual = rng.randn(REPR_DIM)

        result = engine.compute(pred_mean, pred_std, actual)
        assert result.surprise_novelty >= 0.0

    def test_identity_cov_equals_euclidean(
        self, pca_components: np.ndarray, cluster_centers: np.ndarray
    ):
        """With identity covariance, Mahalanobis = Euclidean distance from mean."""
        mean = np.zeros(REPR_DIM)
        cov_inv = np.eye(REPR_DIM)

        engine = DivergenceEngine(
            pca_components=pca_components,
            cluster_centers=cluster_centers,
            baseline_cov_inv=cov_inv,
            baseline_mean=mean,
        )

        pred_mean = np.zeros(REPR_DIM)
        pred_std = np.ones(REPR_DIM)
        actual = np.ones(REPR_DIM) * 0.5

        result = engine.compute(pred_mean, pred_std, actual)
        expected = np.linalg.norm(actual - mean)
        assert abs(result.surprise_novelty - expected) < 1e-10


# ===================================================================
# 5. Probe training + prediction
# ===================================================================


class TestLinearProbe:
    def test_prediction_single(self, rng: np.random.RandomState):
        d, out = 128, 1
        W = rng.randn(out, d)
        b = rng.randn(out)
        probe = LinearProbe(weight=W, bias=b, name="test")

        r = rng.randn(d)
        pred = probe.predict(r)

        expected = W @ r + b
        np.testing.assert_allclose(pred, expected, atol=1e-12)

    def test_prediction_batch(self, rng: np.random.RandomState):
        d, out, n = 128, 10, 50
        W = rng.randn(out, d)
        b = rng.randn(out)
        probe = LinearProbe(weight=W, bias=b, name="test")

        R = rng.randn(n, d)
        preds = probe.predict(R)

        assert preds.shape == (n, out)
        # Check first sample
        expected = W @ R[0] + b
        np.testing.assert_allclose(preds[0], expected, atol=1e-10)

    def test_ols_training(self, rng: np.random.RandomState):
        """OLS on perfectly linear data should achieve R²~1."""
        d = 128
        n = 1000
        true_w = rng.randn(d)
        true_b = 0.5

        X = rng.randn(n, d)
        y = X @ true_w + true_b

        probe, stats = ProbeTrainer.train_ols(X, y, name="perfect")
        assert stats["r_squared_mean"] > 0.999

    def test_ols_with_noise(self, rng: np.random.RandomState):
        """OLS with noise should have R² < 1 but reasonable."""
        d = 128
        n = 5000
        true_w = rng.randn(d)
        true_b = 0.5

        X = rng.randn(n, d)
        y = X @ true_w + true_b + rng.randn(n) * 0.1

        probe, stats = ProbeTrainer.train_ols(X, y, name="noisy")
        assert stats["r_squared_mean"] > 0.9

    def test_multidim_output(self, rng: np.random.RandomState):
        """Test probe with multi-dimensional output."""
        d, out = 128, 10
        n = 1000
        true_W = rng.randn(out, d)
        true_b = rng.randn(out)

        X = rng.randn(n, d)
        Y = X @ true_W.T + true_b

        probe, stats = ProbeTrainer.train_ols(X, Y, name="multi")
        assert stats["r_squared_mean"] > 0.999
        assert stats["output_dim"] == 10


# ===================================================================
# 6. Probe divergence computation
# ===================================================================


class TestProbeDivergence:
    def test_divergence_output(self, rng: np.random.RandomState):
        d = 128
        probes = {
            "spread": LinearProbe(rng.randn(1, d), rng.randn(1), "spread"),
            "flow": LinearProbe(rng.randn(1, d), rng.randn(1), "flow"),
        }
        bank = ProbeBank(probes=probes)

        imagined = rng.randn(d)
        actual = rng.randn(d)

        deviations = bank.compute_divergence(imagined, actual)
        assert len(deviations) == 2
        for dev in deviations:
            assert isinstance(dev, ProbeDeviation)
            assert dev.deviation_norm >= 0.0

    def test_zero_divergence_when_equal(self, rng: np.random.RandomState):
        d = 128
        W = rng.randn(1, d)
        b = rng.randn(1)
        bank = ProbeBank(probes={"test": LinearProbe(W, b, "test")})

        v = rng.randn(d)
        deviations = bank.compute_divergence(v, v)
        assert deviations[0].deviation_norm < 1e-10

    def test_logging(self, rng: np.random.RandomState, tmp_path: Path):
        d = 128
        log_path = tmp_path / "probe_log.jsonl"
        probes = {"spread": LinearProbe(rng.randn(1, d), rng.randn(1), "spread")}
        bank = ProbeBank(probes=probes, log_path=log_path)

        bank.compute_divergence(rng.randn(d), rng.randn(d), timestamp=1000.0)
        bank.close()

        import json
        with open(log_path) as f:
            lines = f.readlines()
        assert len(lines) == 1
        entry = json.loads(lines[0])
        assert entry["timestamp"] == 1000.0
        assert entry["name"] == "spread"


# ===================================================================
# 7. Signal rolling statistics
# ===================================================================


class TestSignalAggregator:
    def test_persistence_windows(self):
        """Persistence should use correct window sizes."""
        agg = SignalAggregator(
            persistence_windows_s=[2.0, 4.0],
            cadence_s=1.0,
        )
        # Window sizes: 2 and 4 samples
        # Push 4 samples
        for i in range(4):
            agg.update(
                surprise_magnitude=float(i + 1),
                surprise_novelty=0.0,
                surprise_pca=np.zeros(5),
                probe_deviations={},
                timestamp=float(i),
            )

        snap = agg.update(
            surprise_magnitude=5.0,
            surprise_novelty=0.0,
            surprise_pca=np.zeros(5),
            probe_deviations={},
            timestamp=4.0,
        )

        # 2-sample window: mean of [4.0, 5.0] = 4.5
        assert abs(snap.surprise_persistence[0] - 4.5) < 1e-10
        # 4-sample window: mean of [2.0, 3.0, 4.0, 5.0] = 3.5
        assert abs(snap.surprise_persistence[1] - 3.5) < 1e-10

    def test_causal_only_past_data(self):
        """Rolling windows must only use past data, never future data."""
        agg = SignalAggregator(
            persistence_windows_s=[3.0],
            cadence_s=1.0,
        )

        values = [1.0, 2.0, 3.0, 10.0, 20.0]
        snapshots = []
        for i, v in enumerate(values):
            snap = agg.update(
                surprise_magnitude=v,
                surprise_novelty=0.0,
                surprise_pca=np.zeros(5),
                probe_deviations={},
                timestamp=float(i),
            )
            snapshots.append(snap)

        # At t=2 (3rd sample), 3-sample window: mean([1, 2, 3]) = 2.0
        assert abs(snapshots[2].surprise_persistence[0] - 2.0) < 1e-10
        # This should NOT be influenced by future values 10, 20

    def test_warmup_nan(self):
        """Before windows are full, persistence should be NaN."""
        agg = SignalAggregator(
            persistence_windows_s=[5.0],
            cadence_s=1.0,
        )

        snap = agg.update(
            surprise_magnitude=1.0,
            surprise_novelty=0.0,
            surprise_pca=np.zeros(5),
            probe_deviations={},
            timestamp=0.0,
        )

        assert not snap.is_warm
        assert np.isnan(snap.surprise_persistence[0])

    def test_is_warm_flag(self):
        """is_warm should be True once all windows are full."""
        agg = SignalAggregator(
            persistence_windows_s=[2.0, 3.0],
            cadence_s=1.0,
        )

        # Need 3 samples for the largest window
        for i in range(2):
            snap = agg.update(
                surprise_magnitude=1.0,
                surprise_novelty=0.0,
                surprise_pca=np.zeros(5),
                probe_deviations={},
                timestamp=float(i),
            )
            assert not snap.is_warm

        snap = agg.update(
            surprise_magnitude=1.0,
            surprise_novelty=0.0,
            surprise_pca=np.zeros(5),
            probe_deviations={},
            timestamp=2.0,
        )
        assert snap.is_warm

    def test_acceleration_positive_trend(self):
        """Acceleration should be positive for increasing magnitudes."""
        agg = SignalAggregator(
            persistence_windows_s=[5.0],
            cadence_s=1.0,
        )

        for i in range(10):
            snap = agg.update(
                surprise_magnitude=float(i),
                surprise_novelty=0.0,
                surprise_pca=np.zeros(5),
                probe_deviations={},
                timestamp=float(i),
            )

        assert snap.surprise_acceleration > 0.0

    def test_acceleration_negative_trend(self):
        """Acceleration should be negative for decreasing magnitudes."""
        agg = SignalAggregator(
            persistence_windows_s=[5.0],
            cadence_s=1.0,
        )

        for i in range(10):
            snap = agg.update(
                surprise_magnitude=float(10 - i),
                surprise_novelty=0.0,
                surprise_pca=np.zeros(5),
                probe_deviations={},
                timestamp=float(i),
            )

        assert snap.surprise_acceleration < 0.0

    def test_acceleration_constant_is_zero(self):
        """Acceleration should be ~0 for constant magnitudes."""
        agg = SignalAggregator(
            persistence_windows_s=[5.0],
            cadence_s=1.0,
        )

        for i in range(10):
            snap = agg.update(
                surprise_magnitude=3.0,
                surprise_novelty=0.0,
                surprise_pca=np.zeros(5),
                probe_deviations={},
                timestamp=float(i),
            )

        assert abs(snap.surprise_acceleration) < 1e-10


# ===================================================================
# 8. Feature vector dimensionality
# ===================================================================


class TestFeatureVector:
    def test_divergence_result_feature_dim(self, engine: DivergenceEngine, rng: np.random.RandomState):
        pred_mean = rng.randn(REPR_DIM)
        pred_std = np.ones(REPR_DIM)
        actual = rng.randn(REPR_DIM)

        result = engine.compute(pred_mean, pred_std, actual)
        fv = result.to_feature_vector()

        expected_dim = 1 + N_COMPONENTS + N_CLUSTERS + 1
        assert fv.shape == (expected_dim,)

    def test_signal_snapshot_feature_dim(self):
        snap = SignalSnapshot(
            timestamp=0.0,
            surprise_magnitude=1.0,
            surprise_persistence=np.array([1.0, 2.0, 3.0]),
            surprise_acceleration=0.5,
            surprise_novelty=2.0,
            surprise_entropy=1.5,
            probe_deviations={"spread": 0.1, "flow": 0.2},
            is_warm=True,
        )
        fv = snap.to_feature_vector()
        # 1 + 3 + 1 + 1 + 1 + 2 = 9
        assert fv.shape == (9,)


# ===================================================================
# 9. Full pipeline
# ===================================================================


class TestFullPipeline:
    def test_end_to_end(self, engine: DivergenceEngine, rng: np.random.RandomState):
        """Full pipeline: imagination -> reality -> both channels -> feature vector."""
        d = REPR_DIM

        # Create probe bank
        probes = {
            "spread": LinearProbe(rng.randn(1, d), rng.randn(1), "spread"),
            "depth": LinearProbe(rng.randn(10, d), rng.randn(10), "depth"),
            "flow": LinearProbe(rng.randn(1, d), rng.randn(1), "flow"),
        }
        bank = ProbeBank(probes=probes)
        agg = SignalAggregator(cadence_s=0.5)

        # Simulate 20 timesteps
        for t in range(20):
            pred_mean = rng.randn(d) * 0.5
            pred_std = np.abs(rng.randn(d)) + 0.1
            actual = rng.randn(d) * 0.5

            # Channel A
            div_result = engine.compute(pred_mean, pred_std, actual)

            # Channel B
            probe_devs = bank.compute_divergence(pred_mean, actual)
            probe_dev_dict = {p.name: p.deviation_norm for p in probe_devs}

            # Composite signals
            snap = agg.update(
                surprise_magnitude=div_result.surprise_magnitude,
                surprise_novelty=div_result.surprise_novelty,
                surprise_pca=div_result.surprise_pca,
                probe_deviations=probe_dev_dict,
                timestamp=t * 0.5,
            )

            # Feature vectors should be valid
            fv_a = div_result.to_feature_vector()
            assert np.all(np.isfinite(fv_a))

            fv_snap = snap.to_feature_vector()
            # Some may be NaN during warmup
            if snap.is_warm:
                assert np.all(np.isfinite(fv_snap))


# ===================================================================
# 10. Edge cases
# ===================================================================


class TestEdgeCases:
    def test_near_zero_std_clipped(self, engine: DivergenceEngine, rng: np.random.RandomState):
        """Near-zero std should be clipped, not cause NaN/Inf."""
        pred_mean = rng.randn(REPR_DIM)
        pred_std = np.full(REPR_DIM, 1e-20)  # extremely small
        actual = rng.randn(REPR_DIM)

        result = engine.compute(pred_mean, pred_std, actual)

        assert np.all(np.isfinite(result.surprise_z))
        assert np.isfinite(result.surprise_magnitude)

    def test_nan_input_raises(self, engine: DivergenceEngine):
        v = np.ones(REPR_DIM)
        nan_v = np.ones(REPR_DIM)
        nan_v[0] = np.nan

        with pytest.raises(ValueError, match="NaN"):
            engine.compute(nan_v, v, v)

        with pytest.raises(ValueError, match="NaN"):
            engine.compute(v, nan_v, v)

        with pytest.raises(ValueError, match="NaN"):
            engine.compute(v, v, nan_v)

    def test_single_element_window(self):
        """SignalAggregator with window size 1 should work."""
        agg = SignalAggregator(
            persistence_windows_s=[1.0],
            cadence_s=1.0,
        )
        snap = agg.update(
            surprise_magnitude=5.0,
            surprise_novelty=0.0,
            surprise_pca=np.zeros(3),
            probe_deviations={},
            timestamp=0.0,
        )
        assert abs(snap.surprise_persistence[0] - 5.0) < 1e-10

    def test_invalid_shapes_raise(self, rng: np.random.RandomState):
        """Invalid input shapes should raise ValueError."""
        with pytest.raises(ValueError):
            DivergenceEngine(
                pca_components=rng.randn(12),  # 1-D, should be 2-D
                cluster_centers=rng.randn(10, 128),
                baseline_cov_inv=rng.randn(128, 128),
            )

    def test_probe_weight_shape_validation(self):
        with pytest.raises(ValueError):
            LinearProbe(weight=np.zeros(128), bias=np.zeros(1))  # 1-D weight


# ===================================================================
# 11. SurpriseDecomposer fit + save/load
# ===================================================================


class TestSurpriseDecomposer:
    def test_fit_basic(self, rng: np.random.RandomState):
        n, d = 500, 128
        data = rng.randn(n, d)

        decomposer = SurpriseDecomposer(
            n_components=12,
            n_clusters=10,
            random_state=42,
        )
        artifacts = decomposer.fit(data)

        assert artifacts.pca_components.shape == (12, d)
        assert artifacts.cluster_centers.shape == (10, d)
        assert artifacts.baseline_mean.shape == (d,)
        assert artifacts.baseline_cov.shape == (d, d)
        assert artifacts.baseline_cov_inv.shape == (d, d)

    def test_save_load_roundtrip(self, rng: np.random.RandomState, tmp_path: Path):
        n, d = 200, 64
        data = rng.randn(n, d)

        decomposer = SurpriseDecomposer(n_components=5, n_clusters=4, random_state=42)
        artifacts_orig = decomposer.fit(data)

        save_path = tmp_path / "decomp.npz"
        decomposer.save(save_path)

        loaded = SurpriseDecomposer.load(save_path)
        artifacts_loaded = loaded.artifacts

        np.testing.assert_allclose(
            artifacts_orig.pca_components, artifacts_loaded.pca_components
        )
        np.testing.assert_allclose(
            artifacts_orig.cluster_centers, artifacts_loaded.cluster_centers
        )
        np.testing.assert_allclose(
            artifacts_orig.baseline_cov_inv, artifacts_loaded.baseline_cov_inv
        )

    def test_auto_component_selection(self, rng: np.random.RandomState):
        """When n_components is None, auto-select based on variance threshold."""
        n, d = 500, 32
        # Create data with clear low-rank structure
        # Only 5 components have significant variance
        U = rng.randn(n, 5)
        V = rng.randn(5, d)
        data = U @ V + rng.randn(n, d) * 0.01

        decomposer = SurpriseDecomposer(
            n_components=None,
            min_variance_explained=0.90,
            n_clusters=3,
            random_state=42,
        )
        artifacts = decomposer.fit(data)

        # Should select ~5 components
        assert artifacts.pca_components.shape[0] <= 10
        total_explained = np.sum(artifacts.pca_explained_variance_ratio)
        assert total_explained >= 0.90

    def test_pca_variance_explained_ordering(self, rng: np.random.RandomState):
        """Explained variance should be in decreasing order."""
        data = rng.randn(500, 64)
        decomposer = SurpriseDecomposer(n_components=10, n_clusters=5, random_state=42)
        artifacts = decomposer.fit(data)

        ratios = artifacts.pca_explained_variance_ratio
        for i in range(len(ratios) - 1):
            assert ratios[i] >= ratios[i + 1] - 1e-10


# ===================================================================
# 12. ProbeBank save/load
# ===================================================================


class TestProbeBankPersistence:
    def test_save_load_roundtrip(self, rng: np.random.RandomState, tmp_path: Path):
        d = 128
        probes = {
            "spread": LinearProbe(rng.randn(1, d), rng.randn(1), "spread"),
            "depth": LinearProbe(rng.randn(10, d), rng.randn(10), "depth"),
        }
        bank = ProbeBank(probes=probes)

        save_path = tmp_path / "probes.npz"
        bank.save(save_path)

        loaded = ProbeBank.load(save_path)
        assert set(loaded.probe_names) == {"spread", "depth"}

        # Verify weights match
        r = rng.randn(d)
        for name in ["spread", "depth"]:
            np.testing.assert_allclose(
                bank.probes[name].predict(r),
                loaded.probes[name].predict(r),
                atol=1e-12,
            )


# ===================================================================
# 13. PCA entropy
# ===================================================================


class TestPCAEntropy:
    def test_uniform_distribution_max_entropy(self):
        """Uniform PCA magnitudes should give maximum entropy."""
        pca = np.ones(10) * 1.0
        entropy = SignalAggregator._compute_pca_entropy(pca)
        expected = -10 * (0.1 * np.log(0.1))
        assert abs(entropy - expected) < 1e-10

    def test_concentrated_low_entropy(self):
        """Single large component should give low entropy."""
        pca = np.zeros(10)
        pca[0] = 100.0
        entropy = SignalAggregator._compute_pca_entropy(pca)
        assert entropy < 0.1

    def test_zero_vector_zero_entropy(self):
        pca = np.zeros(10)
        entropy = SignalAggregator._compute_pca_entropy(pca)
        assert entropy == 0.0


# ===================================================================
# 14. Performance sanity check
# ===================================================================


class TestPerformance:
    def test_compute_under_1ms(self, engine: DivergenceEngine, rng: np.random.RandomState):
        """Single compute call should be well under 1ms."""
        import time

        pred_mean = rng.randn(REPR_DIM)
        pred_std = np.abs(rng.randn(REPR_DIM)) + 0.1
        actual = rng.randn(REPR_DIM)

        # Warmup
        for _ in range(10):
            engine.compute(pred_mean, pred_std, actual)

        # Benchmark
        n_iter = 1000
        start = time.perf_counter()
        for _ in range(n_iter):
            engine.compute(pred_mean, pred_std, actual)
        elapsed = time.perf_counter() - start

        avg_us = (elapsed / n_iter) * 1e6
        print(f"\nDivergenceEngine.compute: {avg_us:.0f} us/call")
        # Should be well under 1000us (1ms)
        assert avg_us < 1000, f"Too slow: {avg_us:.0f} us/call (target < 1000 us)"
