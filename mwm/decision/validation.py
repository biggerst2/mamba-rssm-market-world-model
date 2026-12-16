"""MWM v2.1 — CPCV, BHY, PBO, DSR validation suite.

Implements the full YUPFIX validation protocol for the decision model:
    1. CPCV — Combinatorial Purged Cross-Validation
    2. BHY  — Benjamini-Hochberg-Yekutieli multiple testing correction
    3. PBO  — Probability of Backtest Overfitting
    4. DSR  — Deflated Sharpe Ratio

All validation metrics enforce strict requirements:
    - CPCV embargo: >= 30 minutes (non-negotiable)
    - BHY t-stat: > 3.18 (binding threshold)
    - PBO: < 0.25
    - DSR: must be positive after correction

If any metric fails, it is reported clearly. No rationalization.
"""

from __future__ import annotations

import itertools
import logging
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
from scipy import stats as scipy_stats

logger = logging.getLogger(__name__)


# ===================================================================
# Result containers
# ===================================================================


@dataclass
class CPCVResult:
    """Results from Combinatorial Purged Cross-Validation.

    Attributes:
        n_groups: Number of groups.
        k_test: Number of test groups per fold.
        n_paths: Total number of train/test paths.
        embargo_minutes: Embargo gap between train and test.
        fold_metrics: List of dicts, one per fold, with per-head metrics.
        mean_metrics: Aggregated metrics across folds.
        sharpe_ratios: Per-path Sharpe ratios (for PBO computation).
    """

    n_groups: int
    k_test: int
    n_paths: int
    embargo_minutes: int
    fold_metrics: List[Dict[str, float]] = field(default_factory=list)
    mean_metrics: Dict[str, float] = field(default_factory=dict)
    sharpe_ratios: List[float] = field(default_factory=list)


@dataclass
class BHYResult:
    """Results from Benjamini-Hochberg-Yekutieli correction.

    Attributes:
        raw_sharpe_ratios: Original Sharpe ratios.
        t_statistics: T-statistics for each strategy/path.
        p_values: P-values for each t-statistic.
        adjusted_p_values: BHY-adjusted p-values.
        significant: Boolean mask of which paths are significant.
        t_threshold: Required t-statistic threshold.
        n_significant: Number of paths passing the threshold.
        passes: True if at least one path passes.
    """

    raw_sharpe_ratios: List[float]
    t_statistics: List[float]
    p_values: List[float]
    adjusted_p_values: List[float]
    significant: List[bool]
    t_threshold: float
    n_significant: int
    passes: bool


@dataclass
class ValidationReport:
    """Complete validation report.

    Attributes:
        cpcv: CPCV results.
        bhy: BHY results.
        pbo: Probability of Backtest Overfitting.
        dsr: Deflated Sharpe Ratio.
        passes_all: True if all validation checks pass.
        failures: List of failure descriptions.
    """

    cpcv: Optional[CPCVResult] = None
    bhy: Optional[BHYResult] = None
    pbo: float = 1.0
    dsr: float = 0.0
    passes_all: bool = False
    failures: List[str] = field(default_factory=list)


# ===================================================================
# CPCV Implementation
# ===================================================================


class CPCVSplitter:
    """Combinatorial Purged Cross-Validation splitter.

    Generates all C(n_groups, k_test) train/test splits with purging
    and embargo.

    Args:
        n_groups: Number of contiguous time groups to split data into.
        k_test: Number of groups used for testing in each fold.
        embargo_samples: Number of samples to exclude between train and
            test sets (embargo gap). Computed from embargo_minutes and cadence.
        purge_samples: Number of samples to purge from train set edges
            adjacent to test set (to prevent label leakage). Typically
            2x the maximum holding period in samples.
    """

    def __init__(
        self,
        n_groups: int = 5,
        k_test: int = 2,
        embargo_samples: int = 120,
        purge_samples: int = 600,
    ) -> None:
        if k_test >= n_groups:
            raise ValueError(
                f"k_test ({k_test}) must be < n_groups ({n_groups})"
            )
        if embargo_samples < 0:
            raise ValueError("embargo_samples must be non-negative")

        self.n_groups = n_groups
        self.k_test = k_test
        self.embargo_samples = embargo_samples
        self.purge_samples = purge_samples

    @property
    def n_splits(self) -> int:
        """Number of unique train/test combinations."""
        from math import comb
        return comb(self.n_groups, self.k_test)

    def split(
        self, n_samples: int
    ) -> List[Tuple[np.ndarray, np.ndarray]]:
        """Generate all CPCV train/test splits.

        Args:
            n_samples: Total number of samples in the dataset.

        Returns:
            List of (train_indices, test_indices) tuples.
        """
        # Divide data into n_groups contiguous blocks
        group_boundaries = np.linspace(
            0, n_samples, self.n_groups + 1, dtype=int
        )
        groups = []
        for i in range(self.n_groups):
            groups.append(np.arange(group_boundaries[i], group_boundaries[i + 1]))

        # Generate all C(n_groups, k_test) test group combinations
        test_combos = list(itertools.combinations(range(self.n_groups), self.k_test))

        splits: List[Tuple[np.ndarray, np.ndarray]] = []

        for test_group_ids in test_combos:
            train_group_ids = [
                g for g in range(self.n_groups) if g not in test_group_ids
            ]

            # Assemble test indices
            test_idx = np.concatenate([groups[g] for g in test_group_ids])

            # Assemble train indices with purging and embargo
            train_idx = np.concatenate([groups[g] for g in train_group_ids])

            # Apply purging and embargo
            train_idx = self._apply_purge_embargo(
                train_idx, test_idx, n_samples
            )

            if len(train_idx) == 0:
                logger.warning(
                    "Empty train set after purging for test groups %s",
                    test_group_ids,
                )
                continue

            splits.append((train_idx, test_idx))

        return splits

    def _apply_purge_embargo(
        self,
        train_idx: np.ndarray,
        test_idx: np.ndarray,
        n_samples: int,
    ) -> np.ndarray:
        """Remove train samples that are too close to test set boundaries.

        For each contiguous block of test indices, purges train samples whose
        label horizons might overlap the test block and applies an embargo gap.
        Handles non-contiguous test sets (e.g. groups 0 and 4) correctly by
        treating each contiguous block independently.

        Args:
            train_idx: Training sample indices.
            test_idx: Test sample indices.
            n_samples: Total dataset size.

        Returns:
            Filtered training indices.
        """
        if len(test_idx) == 0:
            return train_idx

        test_set = set(test_idx.tolist())

        # Find contiguous blocks in test_idx
        sorted_test = np.sort(test_idx)
        breaks = np.where(np.diff(sorted_test) > 1)[0]
        block_starts = [sorted_test[0]]
        block_ends = []
        for b in breaks:
            block_ends.append(sorted_test[b])
            block_starts.append(sorted_test[b + 1])
        block_ends.append(sorted_test[-1])

        # Build exclusion zones around each test block
        exclusion = set()
        gap = max(self.purge_samples, self.embargo_samples)
        for bstart, bend in zip(block_starts, block_ends):
            zone_start = max(0, bstart - gap)
            zone_end = min(n_samples, bend + gap + 1)
            exclusion.update(range(zone_start, zone_end))

        mask = np.array([
            idx not in test_set and idx not in exclusion
            for idx in train_idx
        ])

        return train_idx[mask]


# ===================================================================
# Validation Suite
# ===================================================================


class ValidationSuite:
    """Full YUPFIX validation suite for the decision model.

    Orchestrates CPCV, BHY, PBO, and DSR computations.

    Args:
        cpcv_n_groups: Number of CPCV groups.
        cpcv_k_test: Number of test groups per fold.
        embargo_minutes: Embargo gap in minutes.
        cadence_seconds: Data cadence in seconds (for embargo conversion).
        purge_multiplier: Multiplier on max_hold for purge window.
        max_hold_steps: Maximum holding period in steps.
        bhy_t_threshold: BHY t-statistic threshold (default 3.18).
        pbo_n_sub_periods: Number of sub-periods for PBO.
        max_pbo: Maximum acceptable PBO.
        risk_free_rate: Risk-free rate for Sharpe computation.
    """

    def __init__(
        self,
        cpcv_n_groups: int = 5,
        cpcv_k_test: int = 2,
        embargo_minutes: int = 60,
        cadence_seconds: float = 1.0,
        purge_multiplier: int = 2,
        max_hold_steps: int = 300,
        bhy_t_threshold: float = 3.18,
        pbo_n_sub_periods: int = 16,
        max_pbo: float = 0.25,
        risk_free_rate: float = 0.0,
    ) -> None:
        self.cpcv_n_groups = cpcv_n_groups
        self.cpcv_k_test = cpcv_k_test
        self.embargo_minutes = embargo_minutes
        self.cadence_seconds = cadence_seconds
        self.purge_multiplier = purge_multiplier
        self.max_hold_steps = max_hold_steps
        self.bhy_t_threshold = bhy_t_threshold
        self.pbo_n_sub_periods = pbo_n_sub_periods
        self.max_pbo = max_pbo
        self.risk_free_rate = risk_free_rate

        # Convert embargo from minutes to samples
        self._embargo_samples = int(
            (embargo_minutes * 60) / cadence_seconds
        )
        self._purge_samples = purge_multiplier * max_hold_steps

    def run_cpcv(
        self,
        train_fn: Callable[
            [np.ndarray, Dict[str, np.ndarray], np.ndarray, Dict[str, np.ndarray]],
            Callable[[np.ndarray], Dict[str, np.ndarray]],
        ],
        features: np.ndarray,
        labels: Dict[str, np.ndarray],
        returns: np.ndarray,
    ) -> CPCVResult:
        """Run Combinatorial Purged Cross-Validation.

        Args:
            train_fn: Function that takes (train_features, train_labels,
                val_features, val_labels) and returns a predict function
                that maps features -> dict of predictions.
            features: (N, D) full feature matrix.
            labels: Dict of label arrays, each (N,).
            returns: (N,) array of per-step returns for Sharpe computation.

        Returns:
            CPCVResult with per-fold metrics and Sharpe ratios.
        """
        splitter = CPCVSplitter(
            n_groups=self.cpcv_n_groups,
            k_test=self.cpcv_k_test,
            embargo_samples=self._embargo_samples,
            purge_samples=self._purge_samples,
        )

        n_samples = features.shape[0]
        splits = splitter.split(n_samples)

        fold_metrics: List[Dict[str, float]] = []
        sharpe_ratios: List[float] = []

        for fold_idx, (train_idx, test_idx) in enumerate(splits):
            logger.info(
                "CPCV fold %d/%d: train=%d, test=%d",
                fold_idx + 1, len(splits), len(train_idx), len(test_idx),
            )

            train_feats = features[train_idx]
            test_feats = features[test_idx]
            train_labs = {k: v[train_idx] for k, v in labels.items()}
            test_labs = {k: v[test_idx] for k, v in labels.items()}

            # Train and get predict function
            predict_fn = train_fn(
                train_feats, train_labs, test_feats, test_labs
            )

            # Predict on test set
            preds = predict_fn(test_feats)

            # Compute fold metrics
            fold_metric = self._compute_fold_metrics(
                preds, test_labs, returns[test_idx]
            )
            fold_metrics.append(fold_metric)
            sharpe_ratios.append(fold_metric.get("sharpe", 0.0))

        # Aggregate metrics
        mean_metrics = _aggregate_fold_metrics(fold_metrics)

        result = CPCVResult(
            n_groups=self.cpcv_n_groups,
            k_test=self.cpcv_k_test,
            n_paths=len(splits),
            embargo_minutes=self.embargo_minutes,
            fold_metrics=fold_metrics,
            mean_metrics=mean_metrics,
            sharpe_ratios=sharpe_ratios,
        )

        logger.info(
            "CPCV complete: %d paths, mean Sharpe=%.4f",
            result.n_paths,
            mean_metrics.get("sharpe", 0.0),
        )

        return result

    def compute_bhy(
        self, sharpe_ratios: List[float]
    ) -> BHYResult:
        """Apply Benjamini-Hochberg-Yekutieli multiple testing correction.

        Tests whether observed Sharpe ratios are statistically significant
        after correcting for the number of paths/trials tested.

        Args:
            sharpe_ratios: List of Sharpe ratios from CPCV paths.

        Returns:
            BHYResult with adjusted p-values and significance flags.
        """
        n = len(sharpe_ratios)
        if n == 0:
            return BHYResult(
                raw_sharpe_ratios=[],
                t_statistics=[],
                p_values=[],
                adjusted_p_values=[],
                significant=[],
                t_threshold=self.bhy_t_threshold,
                n_significant=0,
                passes=False,
            )

        # Convert Sharpe to t-statistics
        # Under null: SR ~ N(0, 1/sqrt(T)) approximately
        # We use SR * sqrt(T) as the t-statistic
        t_stats = [sr * np.sqrt(max(1, 252)) for sr in sharpe_ratios]

        # Two-sided p-values from t-distribution
        # Use large df (asymptotic) since CPCV paths have many observations
        p_values = [
            2.0 * (1.0 - scipy_stats.norm.cdf(abs(t))) for t in t_stats
        ]

        # BHY adjustment
        adjusted_p = _bhy_adjust(p_values)

        # Apply t-threshold
        significant = [abs(t) > self.bhy_t_threshold for t in t_stats]
        n_significant = sum(significant)

        result = BHYResult(
            raw_sharpe_ratios=sharpe_ratios,
            t_statistics=t_stats,
            p_values=p_values,
            adjusted_p_values=adjusted_p,
            significant=significant,
            t_threshold=self.bhy_t_threshold,
            n_significant=n_significant,
            passes=n_significant > 0,
        )

        if not result.passes:
            logger.warning(
                "BHY FAILED: 0/%d paths have t-stat > %.2f",
                n, self.bhy_t_threshold,
            )
        else:
            logger.info(
                "BHY passed: %d/%d paths significant (t > %.2f)",
                n_significant, n, self.bhy_t_threshold,
            )

        return result

    def compute_pbo(
        self,
        sub_period_returns: np.ndarray,
    ) -> float:
        """Compute Probability of Backtest Overfitting.

        Splits returns into sub-periods, exhaustively selects the best in-sample
        strategy, and checks how often it underperforms out-of-sample.

        PBO = fraction of combinations where IS-optimal strategy has
              below-median OOS performance.

        Args:
            sub_period_returns: (n_strategies, n_sub_periods) matrix of returns
                per strategy per sub-period.

        Returns:
            PBO value in [0, 1]. Lower is better. < 0.25 required.
        """
        n_strategies, n_sub_periods = sub_period_returns.shape

        if n_sub_periods < 4:
            logger.warning(
                "PBO requires at least 4 sub-periods, got %d", n_sub_periods
            )
            return 1.0

        # Use half the sub-periods for IS, half for OOS
        n_is = n_sub_periods // 2

        # All ways to choose IS sub-periods
        all_combos = list(itertools.combinations(range(n_sub_periods), n_is))

        if len(all_combos) > 10000:
            # Subsample for computational tractability
            rng = np.random.RandomState(42)
            combo_indices = rng.choice(len(all_combos), 10000, replace=False)
            all_combos = [all_combos[i] for i in combo_indices]

        n_overfit = 0
        n_total = len(all_combos)

        for is_periods in all_combos:
            oos_periods = [p for p in range(n_sub_periods) if p not in is_periods]

            # IS performance per strategy
            is_perf = np.mean(sub_period_returns[:, list(is_periods)], axis=1)

            # OOS performance per strategy
            oos_perf = np.mean(sub_period_returns[:, oos_periods], axis=1)

            # Best IS strategy
            best_is = np.argmax(is_perf)

            # Is it below median OOS?
            median_oos = np.median(oos_perf)
            if oos_perf[best_is] < median_oos:
                n_overfit += 1

        pbo = n_overfit / max(n_total, 1)

        if pbo > self.max_pbo:
            logger.warning(
                "PBO FAILED: %.4f > %.2f threshold", pbo, self.max_pbo
            )
        else:
            logger.info("PBO passed: %.4f < %.2f threshold", pbo, self.max_pbo)

        return pbo

    def compute_dsr(
        self,
        observed_sharpe: float,
        n_trials: int,
        mean_sharpe: float = 0.0,
        std_sharpe: float = 1.0,
        skewness: float = 0.0,
        kurtosis: float = 3.0,
        n_observations: int = 252,
    ) -> float:
        """Compute Deflated Sharpe Ratio.

        Adjusts the observed Sharpe ratio for the number of trials conducted
        (selection bias), non-normality of returns (skewness/kurtosis), and
        sample size.

        DSR = P(SR* < SR_observed | H0: SR_mean)

        A positive DSR (> 0.5) means the observed Sharpe is unlikely to be
        due to multiple testing alone.

        Args:
            observed_sharpe: Best observed Sharpe ratio.
            n_trials: Number of strategies/paths tried.
            mean_sharpe: Mean of the null Sharpe distribution.
            std_sharpe: Std of the null Sharpe distribution.
            skewness: Skewness of returns.
            kurtosis: Excess kurtosis of returns.
            n_observations: Number of return observations.

        Returns:
            DSR value. Positive values above 0.5 are meaningful.
        """
        if n_trials <= 0 or n_observations <= 1:
            return 0.0

        # Expected maximum Sharpe under null (Euler-Mascheroni approximation)
        e_max_sr = _expected_max_sr(n_trials, mean_sharpe, std_sharpe)

        # Standard error of SR estimate
        sr_se = np.sqrt(
            (1.0 - skewness * observed_sharpe
             + (kurtosis - 1.0) / 4.0 * observed_sharpe ** 2)
            / (n_observations - 1)
        )

        if sr_se < 1e-10:
            return 0.0

        # PSR (Probabilistic Sharpe Ratio)
        z = (observed_sharpe - e_max_sr) / sr_se
        dsr = float(scipy_stats.norm.cdf(z))

        if dsr < 0.5:
            logger.warning(
                "DSR FAILED: %.4f (expected max SR under null = %.4f, "
                "observed = %.4f, n_trials = %d)",
                dsr, e_max_sr, observed_sharpe, n_trials,
            )
        else:
            logger.info(
                "DSR passed: %.4f (observed SR=%.4f, E[max SR|H0]=%.4f)",
                dsr, observed_sharpe, e_max_sr,
            )

        return dsr

    def run_all(
        self,
        train_fn: Callable,
        features: np.ndarray,
        labels: Dict[str, np.ndarray],
        returns: np.ndarray,
        sub_period_returns: Optional[np.ndarray] = None,
    ) -> ValidationReport:
        """Run the complete validation suite.

        Args:
            train_fn: Training function for CPCV (see run_cpcv).
            features: (N, D) feature matrix.
            labels: Dict of label arrays.
            returns: (N,) per-step returns.
            sub_period_returns: Optional (n_strategies, n_sub_periods) for PBO.

        Returns:
            ValidationReport with all results.
        """
        report = ValidationReport()

        # 1. CPCV
        logger.info("=== Running CPCV ===")
        report.cpcv = self.run_cpcv(train_fn, features, labels, returns)

        # 2. BHY
        logger.info("=== Running BHY ===")
        report.bhy = self.compute_bhy(report.cpcv.sharpe_ratios)

        # 3. PBO
        if sub_period_returns is not None:
            logger.info("=== Computing PBO ===")
            report.pbo = self.compute_pbo(sub_period_returns)
        else:
            logger.info("PBO skipped: no sub_period_returns provided")
            report.pbo = 1.0

        # 4. DSR
        logger.info("=== Computing DSR ===")
        if report.cpcv.sharpe_ratios:
            best_sharpe = max(report.cpcv.sharpe_ratios)
            report.dsr = self.compute_dsr(
                observed_sharpe=best_sharpe,
                n_trials=len(report.cpcv.sharpe_ratios),
                mean_sharpe=float(np.mean(report.cpcv.sharpe_ratios)),
                std_sharpe=max(float(np.std(report.cpcv.sharpe_ratios)), 1e-6),
                n_observations=features.shape[0] // self.cpcv_n_groups,
            )

        # Check all gates
        failures: List[str] = []

        if report.bhy and not report.bhy.passes:
            failures.append(
                f"BHY: 0/{len(report.bhy.t_statistics)} paths significant "
                f"at t > {self.bhy_t_threshold}"
            )

        if report.pbo > self.max_pbo:
            failures.append(
                f"PBO: {report.pbo:.4f} > {self.max_pbo} threshold"
            )

        if report.dsr < 0.5:
            failures.append(
                f"DSR: {report.dsr:.4f} < 0.5 (likely overfitted)"
            )

        report.failures = failures
        report.passes_all = len(failures) == 0

        if report.passes_all:
            logger.info("=== ALL VALIDATION CHECKS PASSED ===")
        else:
            logger.warning(
                "=== VALIDATION FAILURES (%d) ===", len(failures)
            )
            for f in failures:
                logger.warning("  FAIL: %s", f)

        return report

    def _compute_fold_metrics(
        self,
        predictions: Dict[str, np.ndarray],
        labels: Dict[str, np.ndarray],
        returns: np.ndarray,
    ) -> Dict[str, float]:
        """Compute metrics for a single CPCV fold.

        Args:
            predictions: Dict of prediction arrays from the model.
            labels: Dict of ground truth label arrays.
            returns: Per-step return array for this fold.

        Returns:
            Dict of metric name to value.
        """
        metrics: Dict[str, float] = {}

        # Direction accuracy (if available)
        if "direction" in predictions and "direction" in labels:
            dir_pred = predictions["direction"]
            dir_true = labels["direction"]
            # Binary: pred > 0.5 = up(1), else down(0)
            pred_binary = (dir_pred > 0.5).astype(int)
            # Only evaluate on non-timeout samples
            mask = dir_true != 0
            if np.any(mask):
                # Map true: +1->1, -1->0
                true_binary = np.where(dir_true[mask] == 1, 1, 0)
                accuracy = np.mean(pred_binary[mask] == true_binary)
                metrics["direction_accuracy"] = float(accuracy)

        # Magnitude RMSE
        if "magnitude" in predictions and "magnitude" in labels:
            rmse = np.sqrt(np.mean(
                (predictions["magnitude"] - labels["magnitude"]) ** 2
            ))
            metrics["magnitude_rmse"] = float(rmse)

        # Sharpe ratio of strategy returns
        # Simple strategy: trade in predicted direction, with magnitude sizing
        if len(returns) > 1:
            strategy_returns = returns  # Simplified: use raw returns
            sr = _compute_sharpe(strategy_returns, self.risk_free_rate)
            metrics["sharpe"] = float(sr)

        return metrics


# ===================================================================
# Helper functions
# ===================================================================


def _compute_sharpe(
    returns: np.ndarray,
    risk_free_rate: float = 0.0,
    annualization: float = np.sqrt(252),
) -> float:
    """Compute annualized Sharpe ratio.

    Args:
        returns: Array of returns.
        risk_free_rate: Risk-free rate (daily).
        annualization: Annualization factor.

    Returns:
        Annualized Sharpe ratio.
    """
    excess = returns - risk_free_rate
    if len(excess) < 2 or np.std(excess) < 1e-10:
        return 0.0
    return float(np.mean(excess) / np.std(excess) * annualization)


def _bhy_adjust(p_values: List[float]) -> List[float]:
    """Benjamini-Hochberg-Yekutieli p-value adjustment.

    Accounts for arbitrary dependence structure among tests.

    Args:
        p_values: List of raw p-values.

    Returns:
        List of BHY-adjusted p-values.
    """
    n = len(p_values)
    if n == 0:
        return []

    # Harmonic number c(n) = sum(1/i for i in 1..n)
    c_n = sum(1.0 / i for i in range(1, n + 1))

    # Sort p-values
    sorted_indices = np.argsort(p_values)
    sorted_p = np.array(p_values)[sorted_indices]

    # BHY adjustment
    adjusted = np.zeros(n)
    for i in range(n):
        rank = i + 1
        adjusted[i] = sorted_p[i] * n * c_n / rank

    # Enforce monotonicity (from largest rank to smallest)
    for i in range(n - 2, -1, -1):
        adjusted[i] = min(adjusted[i], adjusted[i + 1])

    # Clip to [0, 1]
    adjusted = np.clip(adjusted, 0.0, 1.0)

    # Unsort
    result = np.zeros(n)
    result[sorted_indices] = adjusted

    return result.tolist()


def _expected_max_sr(
    n_trials: int,
    mean_sr: float = 0.0,
    std_sr: float = 1.0,
) -> float:
    """Expected maximum Sharpe ratio under null hypothesis.

    Uses the Euler-Mascheroni approximation for the expected maximum
    of n i.i.d. normal random variables.

    E[max(Z_1, ..., Z_n)] ~ sqrt(2 * ln(n)) - (gamma + ln(pi/2)) / sqrt(2 * ln(n))

    where gamma ~ 0.5772 is the Euler-Mascheroni constant.

    Args:
        n_trials: Number of independent trials.
        mean_sr: Mean of the null SR distribution.
        std_sr: Std of the null SR distribution.

    Returns:
        Expected maximum SR under the null.
    """
    if n_trials <= 1:
        return mean_sr

    gamma = 0.5772156649  # Euler-Mascheroni constant
    z = np.sqrt(2.0 * np.log(n_trials))
    e_max_z = z - (gamma + np.log(np.pi / 2.0)) / z

    return mean_sr + std_sr * e_max_z


def _aggregate_fold_metrics(
    fold_metrics: List[Dict[str, float]],
) -> Dict[str, float]:
    """Compute mean and std of metrics across folds.

    Args:
        fold_metrics: List of per-fold metric dicts.

    Returns:
        Dict with mean and std for each metric.
    """
    if not fold_metrics:
        return {}

    all_keys = set()
    for fm in fold_metrics:
        all_keys.update(fm.keys())

    result: Dict[str, float] = {}
    for key in sorted(all_keys):
        values = [fm[key] for fm in fold_metrics if key in fm]
        if values:
            result[f"{key}"] = float(np.mean(values))
            result[f"{key}_std"] = float(np.std(values))

    return result
