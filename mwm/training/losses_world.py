"""MWM v2.1 — Loss functions for world model (Mamba-RSSM) training.

Implements the DreamerV3 loss formulation:

    L_total = w_recon * L_reconstruction
              + w_kl * L_kl
              + w_aux * L_auxiliary

KL loss uses the DreamerV3 balancing scheme with free bits:
    L_kl = balance * KL(sg(posterior) || prior)       [train prior toward posterior]
         + (1 - balance) * KL(posterior || sg(prior))  [train posterior toward prior]

Both KL terms use free_nats thresholding to prevent KL collapse.

CRITICAL: All losses operate on r_t sequences from frozen perception.
The world model NEVER sees returns, PnL, or raw price data.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from mwm.models.world_model import symlog

logger = logging.getLogger(__name__)


# ===================================================================
# Configuration
# ===================================================================


@dataclass
class WorldModelLossConfig:
    """Configuration for world model loss computation."""

    # Loss weights
    w_reconstruction: float = 1.0
    w_kl: float = 1.0  # increased from 0.5 — prior needs stronger gradient signal
    w_auxiliary: float = 0.1

    # KL settings (DreamerV3)
    free_nats: float = 0.1  # lowered from 1.0 — was masking per-category KL gradient
    kl_balance: float = 0.8  # weight on KL(sg(post) || prior)

    # Whether to use symlog on reconstruction targets
    use_symlog: bool = True


# ===================================================================
# KL divergence for categorical distributions
# ===================================================================


def categorical_kl_divergence(
    logits_p: torch.Tensor,
    logits_q: torch.Tensor,
) -> torch.Tensor:
    """Compute KL(p || q) for categorical distributions specified by logits.

    KL(p || q) = sum_x p(x) * (log p(x) - log q(x))

    Args:
        logits_p: (..., z_categories, z_classes) — logits for distribution p.
        logits_q: (..., z_categories, z_classes) — logits for distribution q.

    Returns:
        kl: (..., z_categories) — KL divergence per category.
    """
    p = F.softmax(logits_p, dim=-1)
    log_p = F.log_softmax(logits_p, dim=-1)
    log_q = F.log_softmax(logits_q, dim=-1)

    # KL = sum_x p(x) * (log p(x) - log q(x))
    kl = (p * (log_p - log_q)).sum(dim=-1)  # (..., z_categories)
    return kl


def dreamerv3_kl_loss(
    posterior_logits: torch.Tensor,
    prior_logits: torch.Tensor,
    free_nats: float = 1.0,
    kl_balance: float = 0.8,
) -> Dict[str, torch.Tensor]:
    """Compute the DreamerV3 balanced KL loss with free bits.

    The loss has two components:
    1. Dynamics loss: KL(sg(posterior) || prior) — trains prior toward posterior
    2. Representation loss: KL(posterior || sg(prior)) — trains posterior toward prior

    Free bits: each KL term is max(free_nats, KL) to prevent collapse.

    Args:
        posterior_logits: (B, T, z_categories, z_classes) — posterior logits.
        prior_logits: (B, T, z_categories, z_classes) — prior logits.
        free_nats: Minimum KL threshold per category (free bits).
        kl_balance: Weight on dynamics loss (1 - balance on representation loss).

    Returns:
        Dict with:
            kl_loss: scalar — combined balanced KL loss.
            kl_dynamics: scalar — dynamics component (for logging).
            kl_representation: scalar — representation component (for logging).
            kl_raw: scalar — raw KL without free bits (for monitoring).
    """
    # Dynamics loss: train prior toward posterior (stop grad on posterior)
    kl_dyn = categorical_kl_divergence(
        posterior_logits.detach(),  # sg(posterior)
        prior_logits,
    )  # (B, T, z_categories)

    # Representation loss: train posterior toward prior (stop grad on prior)
    kl_rep = categorical_kl_divergence(
        posterior_logits,
        prior_logits.detach(),  # sg(prior)
    )  # (B, T, z_categories)

    # Raw KL for monitoring (no stop gradient, no free bits)
    kl_raw = categorical_kl_divergence(
        posterior_logits,
        prior_logits,
    )  # (B, T, z_categories)

    # Apply free bits per category then sum across categories
    kl_dyn_free = torch.clamp(kl_dyn, min=free_nats).sum(dim=-1)  # (B, T)
    kl_rep_free = torch.clamp(kl_rep, min=free_nats).sum(dim=-1)  # (B, T)
    kl_raw_sum = kl_raw.sum(dim=-1)  # (B, T)

    # Average over batch and time
    kl_dyn_mean = kl_dyn_free.mean()
    kl_rep_mean = kl_rep_free.mean()
    kl_raw_mean = kl_raw_sum.mean()

    # Balanced combination
    kl_loss = kl_balance * kl_dyn_mean + (1.0 - kl_balance) * kl_rep_mean

    return {
        "kl_loss": kl_loss,
        "kl_dynamics": kl_dyn_mean,
        "kl_representation": kl_rep_mean,
        "kl_raw": kl_raw_mean,
    }


# ===================================================================
# Reconstruction loss
# ===================================================================


def reconstruction_loss(
    r_pred_mean: torch.Tensor,
    r_pred_std: torch.Tensor,
    r_target: torch.Tensor,
    use_symlog: bool = True,
    mask: Optional[torch.Tensor] = None,
) -> Dict[str, torch.Tensor]:
    """Compute reconstruction loss for predicted r_{t+1}.

    Uses Gaussian negative log-likelihood:
        NLL = 0.5 * ((target - mean) / std)^2 + log(std) + 0.5 * log(2*pi)

    Optionally applies symlog transform to targets for scale invariance
    (DreamerV3 approach).

    Args:
        r_pred_mean: (B, T, r_dim) — predicted mean.
        r_pred_std: (B, T, r_dim) — predicted std (positive).
        r_target: (B, T, r_dim) — target r_{t+1} values.
        use_symlog: Whether to apply symlog to targets and predictions.
        mask: Optional (B, T) bool mask for valid timesteps.

    Returns:
        Dict with:
            recon_loss: scalar — mean Gaussian NLL.
            recon_mse: scalar — MSE for monitoring (in original space).
    """
    if use_symlog:
        target = symlog(r_target)
        mean = r_pred_mean  # predictor learns to output in symlog space
    else:
        target = r_target
        mean = r_pred_mean

    # Gaussian NLL per dimension
    var = r_pred_std ** 2 + 1e-8
    nll = 0.5 * ((target - mean) ** 2 / var + torch.log(var))  # (B, T, r_dim)

    # Sum across r_dim, then average over batch and time
    nll_per_step = nll.sum(dim=-1)  # (B, T)

    if mask is not None:
        nll_per_step = nll_per_step * mask.float()
        recon_loss = nll_per_step.sum() / mask.float().sum().clamp(min=1.0)
    else:
        recon_loss = nll_per_step.mean()

    # MSE for monitoring (in original r_t space, no symlog)
    mse = F.mse_loss(r_pred_mean, r_target if not use_symlog else symlog(r_target))

    return {
        "recon_loss": recon_loss,
        "recon_mse": mse,
    }


# ===================================================================
# Combined world model loss
# ===================================================================


class WorldModelLoss(nn.Module):
    """Combined loss for Mamba-RSSM world model training.

    Combines:
        1. Reconstruction loss (Gaussian NLL on predicted r_{t+1})
        2. KL loss (DreamerV3 balanced with free bits)
        3. Auxiliary loss (optional, on auxiliary predictions)

    Args:
        config: WorldModelLossConfig with weights and KL settings.
    """

    def __init__(self, config: WorldModelLossConfig | None = None) -> None:
        super().__init__()
        self.config = config or WorldModelLossConfig()

    def forward(
        self,
        r_pred_mean: torch.Tensor,
        r_pred_std: torch.Tensor,
        r_target: torch.Tensor,
        posterior_logits: torch.Tensor,
        prior_logits: torch.Tensor,
        auxiliary_loss: Optional[torch.Tensor] = None,
        mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, Any]:
        """Compute total world model training loss.

        Args:
            r_pred_mean: (B, T, r_dim) — predicted r_{t+1} mean.
            r_pred_std: (B, T, r_dim) — predicted r_{t+1} std.
            r_target: (B, T, r_dim) — actual r_{t+1} values.
            posterior_logits: (B, T, z_cat, z_cls) — posterior logits.
            prior_logits: (B, T, z_cat, z_cls) — prior logits.
            auxiliary_loss: Optional scalar — pre-computed auxiliary loss.
            mask: Optional (B, T) bool mask for valid timesteps.

        Returns:
            Dict with:
                total: scalar — total weighted loss for backprop.
                reconstruction: scalar — reconstruction component.
                kl: scalar — KL component.
                auxiliary: scalar — auxiliary component.
                kl_dynamics: scalar — KL dynamics sub-component.
                kl_representation: scalar — KL representation sub-component.
                kl_raw: scalar — raw KL (no free bits, for monitoring).
                recon_mse: scalar — reconstruction MSE (for monitoring).
        """
        cfg = self.config

        # 1. Reconstruction loss
        recon_result = reconstruction_loss(
            r_pred_mean, r_pred_std, r_target,
            use_symlog=cfg.use_symlog,
            mask=mask,
        )

        # 2. KL loss
        kl_result = dreamerv3_kl_loss(
            posterior_logits, prior_logits,
            free_nats=cfg.free_nats,
            kl_balance=cfg.kl_balance,
        )

        # 3. Auxiliary loss (optional)
        if auxiliary_loss is not None:
            aux = auxiliary_loss
        else:
            device = r_pred_mean.device
            aux = torch.tensor(0.0, device=device, requires_grad=False)

        # Weighted total
        total = (
            cfg.w_reconstruction * recon_result["recon_loss"]
            + cfg.w_kl * kl_result["kl_loss"]
            + cfg.w_auxiliary * aux
        )

        return {
            "total": total,
            "reconstruction": recon_result["recon_loss"],
            "kl": kl_result["kl_loss"],
            "auxiliary": aux,
            "kl_dynamics": kl_result["kl_dynamics"],
            "kl_representation": kl_result["kl_representation"],
            "kl_raw": kl_result["kl_raw"],
            "recon_mse": recon_result["recon_mse"],
        }
