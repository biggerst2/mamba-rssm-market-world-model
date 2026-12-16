"""MWM v2.1 — Triple-barrier + tradability label construction.

Implements the YUPFIX-consistent triple-barrier labeling scheme:
    - Profit target (PT): first touch of upper barrier
    - Stop loss (SL): first touch of lower barrier
    - Max holding period: timeout if neither barrier hit

Additionally constructs tradability labels based on whether the move
exceeds transaction costs and has sufficient execution quality.

CRITICAL: Labels are constructed from price data only. The label
construction NEVER sees model predictions — it defines ground truth.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class LabelConfig:
    """Configuration for label construction.

    Attributes:
        profit_target_ticks: Upper barrier in ticks.
        stop_loss_ticks: Lower barrier in ticks (positive value).
        max_hold_steps: Maximum holding period in timesteps.
        tick_size: Price increment per tick (e.g. 0.25 for ES).
        min_mfe_ticks: Minimum favorable excursion to qualify as tradable.
        spread_ticks: Estimated half-spread cost in ticks.
        fee_ticks: Estimated per-side fee in ticks.
    """

    profit_target_ticks: float = 4.0
    stop_loss_ticks: float = 3.0
    max_hold_steps: int = 300  # 300 steps @ 1s = 5min; adjust to cadence
    tick_size: float = 0.25
    min_mfe_ticks: float = 2.0
    spread_ticks: float = 0.5
    fee_ticks: float = 0.1


@dataclass
class LabelResult:
    """Structured label output for a dataset.

    Attributes:
        direction: Array of int8 labels: +1 (PT hit), -1 (SL hit), 0 (timeout).
        magnitude: Array of float: actual mid-price displacement in ticks
            at the exit event.
        exit_step: Array of int: step index where the barrier was hit
            (relative to entry).
        mfe: Array of float: maximum favorable excursion in ticks.
        mae: Array of float: maximum adverse excursion in ticks (positive).
        tradability: Array of int8: 1 if tradable, 0 if not.
        confidence_target: Array of int8: 1 if direction was correct, 0 otherwise.
            Defined as: direction label matches sign of actual displacement.
    """

    direction: np.ndarray
    magnitude: np.ndarray
    exit_step: np.ndarray
    mfe: np.ndarray
    mae: np.ndarray
    tradability: np.ndarray
    confidence_target: np.ndarray


class LabelConstructor:
    """Constructs triple-barrier and tradability labels from price series.

    All labels are computed from raw mid-price data at the aggregation cadence.
    No model predictions are involved.

    Args:
        config: LabelConfig with barrier widths and cost parameters.
    """

    def __init__(self, config: Optional[LabelConfig] = None) -> None:
        self.config = config or LabelConfig()

    def compute(self, mid_prices: np.ndarray) -> LabelResult:
        """Compute all labels for a price series.

        Args:
            mid_prices: 1-D array of mid-prices at aggregation cadence.
                Shape (T,).

        Returns:
            LabelResult with arrays of shape (T,). The last
            max_hold_steps entries may have truncated horizons.

        Raises:
            ValueError: If mid_prices is not 1-D or has fewer than 2 elements.
        """
        if mid_prices.ndim != 1:
            raise ValueError(
                f"mid_prices must be 1-D, got shape {mid_prices.shape}"
            )
        if len(mid_prices) < 2:
            raise ValueError("mid_prices must have at least 2 elements")

        cfg = self.config
        T = len(mid_prices)

        direction = np.zeros(T, dtype=np.int8)
        magnitude = np.zeros(T, dtype=np.float64)
        exit_step = np.zeros(T, dtype=np.int64)
        mfe = np.zeros(T, dtype=np.float64)
        mae = np.zeros(T, dtype=np.float64)

        pt_price = cfg.profit_target_ticks * cfg.tick_size
        sl_price = cfg.stop_loss_ticks * cfg.tick_size

        for i in range(T):
            # Forward-looking window
            end = min(i + cfg.max_hold_steps + 1, T)
            future = mid_prices[i + 1 : end] if i + 1 < end else np.array([])

            if len(future) == 0:
                # No future data — label as timeout with zero displacement
                direction[i] = 0
                magnitude[i] = 0.0
                exit_step[i] = 0
                mfe[i] = 0.0
                mae[i] = 0.0
                continue

            # Price path relative to entry
            displacements = future - mid_prices[i]

            # Favorable and adverse excursions
            max_up = np.max(displacements)
            max_down = np.min(displacements)

            mfe[i] = max(max_up, -max_down) / cfg.tick_size
            mae[i] = max(-max_down, max_up) / cfg.tick_size
            # More precise MFE/MAE: compute for both long and short
            # For direction-agnostic: use absolute max favorable
            mfe_up = max_up / cfg.tick_size
            mae_up = -max_down / cfg.tick_size  # adverse for long
            mfe_down = -max_down / cfg.tick_size
            mae_down = max_up / cfg.tick_size  # adverse for short

            # Find first crossing of each barrier
            pt_up_cross = _first_crossing(displacements, pt_price)
            sl_down_cross = _first_crossing(-displacements, sl_price)
            # Also check downward PT and upward SL for short trades
            pt_down_cross = _first_crossing(-displacements, pt_price)
            sl_up_cross = _first_crossing(displacements, sl_price)

            # Determine which barrier was hit first (long perspective)
            # Up barrier: profit target for longs
            # Down barrier: stop loss for longs
            up_hit = pt_up_cross  # step when price rose by PT
            down_hit = sl_down_cross  # step when price fell by SL

            if up_hit == -1 and down_hit == -1:
                # Timeout: neither barrier hit
                direction[i] = 0
                exit_idx = len(displacements) - 1
                magnitude[i] = displacements[exit_idx] / cfg.tick_size
                exit_step[i] = exit_idx + 1
            elif up_hit == -1:
                # Only SL hit
                direction[i] = -1
                magnitude[i] = displacements[down_hit] / cfg.tick_size
                exit_step[i] = down_hit + 1
            elif down_hit == -1:
                # Only PT hit
                direction[i] = 1
                magnitude[i] = displacements[up_hit] / cfg.tick_size
                exit_step[i] = up_hit + 1
            elif up_hit <= down_hit:
                # PT hit first
                direction[i] = 1
                magnitude[i] = displacements[up_hit] / cfg.tick_size
                exit_step[i] = up_hit + 1
            else:
                # SL hit first
                direction[i] = -1
                magnitude[i] = displacements[down_hit] / cfg.tick_size
                exit_step[i] = down_hit + 1

            # Direction-aware MFE/MAE
            if direction[i] == 1:
                mfe[i] = mfe_up
                mae[i] = mae_up
            elif direction[i] == -1:
                mfe[i] = mfe_down
                mae[i] = mae_down
            else:
                # Timeout: use absolute
                mfe[i] = max(mfe_up, mfe_down)
                mae[i] = min(mae_up, mae_down)

        # Tradability: move exceeded costs AND sufficient MFE
        total_cost_ticks = cfg.spread_ticks + cfg.fee_ticks
        tradability = (
            (np.abs(magnitude) > total_cost_ticks)
            & (mfe >= cfg.min_mfe_ticks)
            & (direction != 0)  # timeout is not tradable
        ).astype(np.int8)

        # Confidence target: direction was correct
        # Correct means: label direction matches sign of actual displacement
        actual_sign = np.sign(magnitude)
        confidence_target = (
            (direction != 0)
            & (direction == actual_sign)
        ).astype(np.int8)

        return LabelResult(
            direction=direction,
            magnitude=magnitude,
            exit_step=exit_step,
            mfe=mfe,
            mae=mae,
            tradability=tradability,
            confidence_target=confidence_target,
        )

    def compute_abstention_target(
        self,
        confidence_scores: np.ndarray,
        tradability_scores: np.ndarray,
        novelty_scores: np.ndarray,
        confidence_threshold: float,
        tradability_threshold: float,
        novelty_threshold: float,
    ) -> np.ndarray:
        """Compute abstention target from model outputs and thresholds.

        Abstention = 1 (should abstain) when ANY of:
            - confidence < threshold
            - tradability < threshold
            - novelty > threshold (OOD)

        Args:
            confidence_scores: Model confidence predictions, shape (N,).
            tradability_scores: Model tradability predictions, shape (N,).
            novelty_scores: Surprise novelty values, shape (N,).
            confidence_threshold: Minimum confidence to trade.
            tradability_threshold: Minimum tradability to trade.
            novelty_threshold: Maximum novelty before OOD flag.

        Returns:
            Binary array, shape (N,). 1 = should abstain.
        """
        should_abstain = (
            (confidence_scores < confidence_threshold)
            | (tradability_scores < tradability_threshold)
            | (novelty_scores > novelty_threshold)
        )
        return should_abstain.astype(np.int8)


def _first_crossing(values: np.ndarray, threshold: float) -> int:
    """Find index of first crossing above threshold.

    Args:
        values: 1-D array of values.
        threshold: Threshold to cross.

    Returns:
        Index of first crossing, or -1 if never crossed.
    """
    crossings = np.where(values >= threshold)[0]
    if len(crossings) == 0:
        return -1
    return int(crossings[0])


def compute_causality_mask(
    labels: LabelResult,
    max_hold_steps: int,
) -> np.ndarray:
    """Create mask indicating which samples have complete label horizons.

    Samples near the end of the series have truncated forward horizons
    and should be excluded from training (but can be used for inference).

    Args:
        labels: LabelResult from compute().
        max_hold_steps: Maximum holding period in steps.

    Returns:
        Boolean mask, shape (T,). True = complete horizon, safe for training.
    """
    T = len(labels.direction)
    # A sample has a complete horizon if there are at least max_hold_steps
    # future observations after it
    mask = np.zeros(T, dtype=bool)
    mask[: T - max_hold_steps] = True
    return mask
