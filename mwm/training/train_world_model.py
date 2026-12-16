"""MWM v2.1 — World model (Mamba-RSSM) training loop.

Trains the world model on frozen perception r_t sequences. Implements:
    - DreamerV3 loss with KL balancing and free bits
    - Gumbel-Softmax temperature annealing
    - Rollout validation at configurable intervals
    - wandb logging for all metrics
    - Cadence selection infrastructure

CRITICAL: The world model NEVER sees returns. It trains purely on r_t sequences
produced by the frozen perception model.
"""

from __future__ import annotations

import json
import logging
import math
import os
import random
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, TensorDataset

from mwm.models.world_model import MambaRSSM, WorldModelConfig, WorldModelState, symlog
from mwm.training.losses_world import WorldModelLoss, WorldModelLossConfig

logger = logging.getLogger(__name__)


# ===================================================================
# Configuration
# ===================================================================


@dataclass
class WorldModelTrainConfig:
    """Full training configuration for the world model."""

    # Model config
    model: WorldModelConfig = field(default_factory=WorldModelConfig)

    # Training
    seed: int = 42
    batch_size: int = 64
    seq_len: int = 64
    lr: float = 3e-4
    weight_decay: float = 1e-4
    warmup_fraction: float = 0.1
    max_epochs: int = 100
    patience: int = 15
    grad_clip: float = 1.0
    fp16: bool = True

    # Loss
    loss: WorldModelLossConfig = field(default_factory=WorldModelLossConfig)

    # Gumbel-Softmax annealing
    gumbel_tau: float = 1.0
    gumbel_tau_min: float = 0.1
    gumbel_anneal_steps: int = 50000

    # Scheduled sampling: linearly increase p_replace from 0.0 to max over training
    scheduled_sampling_max: float = 0.5
    scheduled_sampling_warmup_epochs: int = 0  # start scheduled sampling after this many epochs

    # Cadences
    cadences_ms: List[int] = field(default_factory=lambda: [250, 500, 1000])

    # Paths
    checkpoint_dir: str = "mwm/checkpoints/world_model"
    log_dir: str = "mwm/logs/world_model"

    # wandb
    wandb_project: str = "mwm-world-model"
    wandb_entity: Optional[str] = None

    # Rollout validation
    rollout_steps: int = 40
    rollout_eval_every: int = 5
    n_rollout_samples: int = 100
    require_rollout_gate: bool = True

    @classmethod
    def from_yaml(cls, path: str | Path) -> "WorldModelTrainConfig":
        """Load from YAML config file."""
        import yaml

        with open(path) as f:
            raw = yaml.safe_load(f)

        model_cfg = WorldModelConfig.from_yaml(path)

        train_cfg = raw.get("training", {})
        loss_weights = train_cfg.get("loss_weights", {})
        loss_cfg = WorldModelLossConfig(
            w_reconstruction=loss_weights.get("reconstruction", 1.0),
            w_kl=loss_weights.get("kl", 1.0),
            w_auxiliary=loss_weights.get("auxiliary", 0.1),
            free_nats=train_cfg.get("free_nats", 0.1),
            kl_balance=train_cfg.get("kl_balance", 0.8),
            use_symlog=raw.get("model", {}).get("use_symlog", True),
        )

        return cls(
            model=model_cfg,
            seed=train_cfg.get("seed", 42),
            batch_size=train_cfg.get("batch_size", 64),
            seq_len=train_cfg.get("seq_len", 64),
            lr=train_cfg.get("lr", 3e-4),
            weight_decay=train_cfg.get("weight_decay", 1e-4),
            warmup_fraction=train_cfg.get("warmup_fraction", 0.1),
            max_epochs=train_cfg.get("max_epochs", 100),
            patience=train_cfg.get("patience", 15),
            grad_clip=train_cfg.get("grad_clip", 1.0),
            fp16=train_cfg.get("fp16", True),
            loss=loss_cfg,
            gumbel_tau=train_cfg.get("gumbel_tau", 1.0),
            gumbel_tau_min=train_cfg.get("gumbel_tau_min", 0.1),
            gumbel_anneal_steps=train_cfg.get("gumbel_anneal_steps", 50000),
            scheduled_sampling_max=train_cfg.get("scheduled_sampling_max", 0.5),
            scheduled_sampling_warmup_epochs=train_cfg.get("scheduled_sampling_warmup_epochs", 0),
            cadences_ms=train_cfg.get("cadences_ms", [250, 500, 1000]),
            checkpoint_dir=train_cfg.get(
                "checkpoint_dir",
                "mwm/checkpoints/world_model",
            ),
            log_dir=train_cfg.get(
                "log_dir",
                "mwm/logs/world_model",
            ),
            wandb_project=train_cfg.get("wandb_project", "mwm-world-model"),
            wandb_entity=train_cfg.get("wandb_entity", None),
            rollout_steps=train_cfg.get("rollout_steps", 40),
            rollout_eval_every=train_cfg.get("rollout_eval_every", 5),
            n_rollout_samples=train_cfg.get("n_rollout_samples", 100),
            require_rollout_gate=train_cfg.get("require_rollout_gate", True),
        )


# ===================================================================
# Rollout validation metrics (placeholder infrastructure)
# ===================================================================


@dataclass
class RolloutMetrics:
    """Container for rollout validation metrics.

    These compare imagined trajectories against real subsequent data.
    Currently placeholder — actual metric computation requires trained
    probes that decode r_t back to interpretable quantities.
    """

    spread_transition_chi2: Optional[float] = None
    depth_depletion_ks: Optional[float] = None
    trade_sign_acf_error: Optional[float] = None
    burstiness_ks: Optional[float] = None
    volatility_clustering_ks: Optional[float] = None
    post_aggression_continuation: Optional[float] = None
    local_fill_probability: Optional[float] = None

    # Aggregate
    representation_mse: Optional[float] = None
    representation_correlation: Optional[float] = None

    def passes_gate(self) -> bool:
        """Check if all metrics pass acceptable thresholds.

        This is intentionally fail-closed. If the decoded execution metrics are
        missing, the rollout gate is not implemented enough to certify the
        simulator, so the gate fails.
        """
        critical_metrics = (
            self.spread_transition_chi2,
            self.depth_depletion_ks,
            self.trade_sign_acf_error,
            self.burstiness_ks,
            self.volatility_clustering_ks,
            self.post_aggression_continuation,
            self.local_fill_probability,
        )
        if any(metric is None for metric in critical_metrics):
            return False
        if self.representation_mse is not None:
            # Basic sanity: MSE should not be astronomical
            if self.representation_mse > 100.0:
                return False
        return True

    def to_dict(self) -> Dict[str, Optional[float]]:
        return {
            "spread_transition_chi2": self.spread_transition_chi2,
            "depth_depletion_ks": self.depth_depletion_ks,
            "trade_sign_acf_error": self.trade_sign_acf_error,
            "burstiness_ks": self.burstiness_ks,
            "volatility_clustering_ks": self.volatility_clustering_ks,
            "post_aggression_continuation": self.post_aggression_continuation,
            "local_fill_probability": self.local_fill_probability,
            "representation_mse": self.representation_mse,
            "representation_correlation": self.representation_correlation,
        }


def evaluate_rollouts(
    model: MambaRSSM,
    r_sequences: torch.Tensor,
    n_context: int = 10,
    n_rollout: int = 40,
    n_samples: int = 100,
) -> RolloutMetrics:
    """Evaluate imagined rollouts against real data.

    Takes held-out r_t sequences, uses the first n_context steps to warm up
    the model state, then generates n_rollout imagination steps and compares
    against the real subsequent n_rollout steps.

    Args:
        model: Trained MambaRSSM (should be in eval mode).
        r_sequences: (N, T, r_dim) — held-out sequences, T >= n_context + n_rollout.
        n_context: Number of observed steps for warmup.
        n_rollout: Number of imagination steps.
        n_samples: Number of sequences to evaluate.

    Returns:
        RolloutMetrics with computed metrics.
    """
    model.eval()
    device = next(model.parameters()).device

    N, T, r_dim = r_sequences.shape
    assert T >= n_context + n_rollout, (
        f"Sequences too short: {T} < {n_context} + {n_rollout}"
    )

    # Sample indices
    indices = list(range(min(N, n_samples)))
    r_batch = r_sequences[indices].to(device)  # (n, T, r_dim)
    n = len(indices)

    with torch.no_grad():
        # Warm up: observe first n_context steps
        r_context = r_batch[:, :n_context]  # (n, n_context, r_dim)
        obs_result = model.observe_sequence(r_context)

        # Extract final state for imagination start
        h_final = obs_result["h_seq"][:, -1]  # (n, h_dim)
        z_final = obs_result["z_seq"][:, -1]  # (n, z_cat, z_cls)
        final_logits = obs_result["posterior_logits"][:, -1]

        initial_state = WorldModelState(
            h=h_final, z=z_final, logits=final_logits
        )

        # Imagine rollout
        rollout = model.imagine_rollout(initial_state, n_rollout)
        r_imagined = rollout["r_pred_mean"]  # (n, n_rollout, r_dim)

        # Real future
        r_real = r_batch[:, n_context : n_context + n_rollout]  # (n, n_rollout, r_dim)

        # Compute basic metrics in r_t space
        mse = F.mse_loss(r_imagined, r_real).item()

        # Per-dimension correlation (averaged)
        r_imag_flat = r_imagined.reshape(-1, r_dim)
        r_real_flat = r_real.reshape(-1, r_dim)

        # Pearson correlation per dimension
        imag_centered = r_imag_flat - r_imag_flat.mean(dim=0, keepdim=True)
        real_centered = r_real_flat - r_real_flat.mean(dim=0, keepdim=True)
        numer = (imag_centered * real_centered).sum(dim=0)
        denom = (
            imag_centered.norm(dim=0) * real_centered.norm(dim=0) + 1e-8
        )
        corr = (numer / denom).mean().item()

    return RolloutMetrics(
        representation_mse=mse,
        representation_correlation=corr,
    )


# ===================================================================
# Training loop
# ===================================================================


def seed_everything(seed: int) -> None:
    """Set all random seeds for reproducibility."""
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_lr_scheduler(
    optimizer: torch.optim.Optimizer,
    warmup_steps: int,
    total_steps: int,
) -> torch.optim.lr_scheduler.LambdaLR:
    """Cosine schedule with linear warmup."""

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return step / max(warmup_steps, 1)
        progress = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def get_gumbel_tau(
    step: int,
    tau_start: float = 1.0,
    tau_min: float = 0.1,
    anneal_steps: int = 50000,
) -> float:
    """Exponential annealing of Gumbel-Softmax temperature."""
    if anneal_steps <= 0:
        return tau_min
    decay = tau_min / tau_start
    progress = min(step / anneal_steps, 1.0)
    return tau_start * (decay ** progress)


class WorldModelTrainer:
    """Training loop for the Mamba-RSSM world model.

    Handles:
        - Training with DreamerV3 loss
        - Gumbel-Softmax temperature annealing
        - Validation and rollout evaluation
        - Checkpointing and early stopping
        - wandb logging

    Args:
        config: WorldModelTrainConfig with all settings.
        model: MambaRSSM instance.
        train_data: (N_train, T, r_dim) tensor of training r_t sequences.
        val_data: (N_val, T, r_dim) tensor of validation r_t sequences.
        device: Device to train on.
    """

    def __init__(
        self,
        config: WorldModelTrainConfig,
        model: MambaRSSM,
        train_data: torch.Tensor,
        val_data: torch.Tensor,
        device: torch.device | str = "cpu",
    ) -> None:
        self.config = config
        self.model = model.to(device)
        self.device = torch.device(device) if isinstance(device, str) else device

        # Data
        self.train_data = train_data
        self.val_data = val_data

        # Loss
        self.criterion = WorldModelLoss(config.loss)

        # Optimizer
        self.optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=config.lr,
            weight_decay=config.weight_decay,
        )

        # Scheduler
        steps_per_epoch = max(len(train_data) // config.batch_size, 1)
        total_steps = steps_per_epoch * config.max_epochs
        warmup_steps = int(total_steps * config.warmup_fraction)
        self.scheduler = get_lr_scheduler(self.optimizer, warmup_steps, total_steps)

        # AMP scaler
        self.scaler = torch.amp.GradScaler("cuda", enabled=config.fp16 and device != "cpu")
        self.amp_dtype = torch.float16 if config.fp16 and device != "cpu" else torch.float32

        # State
        self.global_step = 0
        self.best_val_loss = float("inf")
        self.patience_counter = 0

        # Paths
        self.checkpoint_dir = Path(config.checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

        # wandb (lazy init)
        self._wandb_run = None

    def _init_wandb(self) -> None:
        """Initialize wandb run if not already done."""
        try:
            import wandb

            if self._wandb_run is None:
                self._wandb_run = wandb.init(
                    project=self.config.wandb_project,
                    entity=self.config.wandb_entity,
                    config={
                        "model": self.config.model.to_dict(),
                        "training": {
                            "batch_size": self.config.batch_size,
                            "seq_len": self.config.seq_len,
                            "lr": self.config.lr,
                            "weight_decay": self.config.weight_decay,
                            "max_epochs": self.config.max_epochs,
                            "grad_clip": self.config.grad_clip,
                        },
                        "loss": {
                            "w_reconstruction": self.config.loss.w_reconstruction,
                            "w_kl": self.config.loss.w_kl,
                            "w_auxiliary": self.config.loss.w_auxiliary,
                            "free_nats": self.config.loss.free_nats,
                            "kl_balance": self.config.loss.kl_balance,
                        },
                    },
                )
        except ImportError:
            logger.warning("wandb not available, skipping logging.")

    def _log_wandb(self, metrics: Dict[str, Any], step: int) -> None:
        """Log metrics to wandb if available."""
        if self._wandb_run is not None:
            import wandb

            prefixed = {f"world_model/{k}": v for k, v in metrics.items()}
            wandb.log(prefixed, step=step)

    def _sample_batch(
        self,
        data: torch.Tensor,
        batch_size: int,
    ) -> torch.Tensor:
        """Sample a random batch of r_t sequences.

        Args:
            data: (N, T, r_dim) — full dataset.
            batch_size: Number of sequences to sample.

        Returns:
            (batch_size, seq_len, r_dim) — sampled and cropped sequences.
        """
        N, T, r_dim = data.shape
        seq_len = min(self.config.seq_len, T)

        # Random sequence indices
        indices = torch.randint(0, N, (batch_size,))
        batch = data[indices]  # (B, T, r_dim)

        # Random temporal crop
        if T > seq_len:
            start = torch.randint(0, T - seq_len, (1,)).item()
            batch = batch[:, start : start + seq_len]

        return batch.to(self.device)

    def _get_p_replace(self, epoch: int) -> float:
        """Compute scheduled sampling replacement probability for current epoch.

        Linearly increases from 0.0 to scheduled_sampling_max over training,
        starting after scheduled_sampling_warmup_epochs.

        Args:
            epoch: Current epoch (0-indexed).

        Returns:
            Probability of replacing real r_t with model's own prediction.
        """
        cfg = self.config
        if epoch < cfg.scheduled_sampling_warmup_epochs:
            return 0.0
        effective_epoch = epoch - cfg.scheduled_sampling_warmup_epochs
        effective_max = cfg.max_epochs - cfg.scheduled_sampling_warmup_epochs
        if effective_max <= 0:
            return cfg.scheduled_sampling_max
        progress = min(effective_epoch / effective_max, 1.0)
        return progress * cfg.scheduled_sampling_max

    def _observe_with_scheduled_sampling(
        self,
        batch: torch.Tensor,
        p_replace: float,
    ) -> Dict[str, Any]:
        """Observe sequence with scheduled sampling.

        At each timestep, with probability p_replace, replaces the real r_t
        with the model's own predicted r_t (mean, detached) from the previous
        state. This forces the model to learn to handle its own prediction
        errors during training, reducing the train/test mismatch that kills
        multi-step rollout quality.

        Args:
            batch: (B, T, r_dim) — real r_t sequences.
            p_replace: Probability of replacing real r_t with model prediction.

        Returns:
            Same dict as model.observe_sequence, plus 'n_replaced' count.
        """
        B, T, r_dim = batch.shape
        device = batch.device

        state = self.model.initial_state(B, device)

        h_list = []
        z_list = []
        prior_list = []
        post_list = []
        n_replaced = 0

        for t in range(T):
            r_real = batch[:, t]  # (B, r_dim)

            # Scheduled sampling: possibly replace r_real with model prediction
            if t > 0 and p_replace > 0.0 and random.random() < p_replace:
                # Get model's own prediction from previous state (detached)
                with torch.no_grad():
                    r_pred_mean, _ = self.model.predict_r(state)
                r_input = r_pred_mean.detach()  # (B, r_dim) — no gradient through replacement
                n_replaced += 1
            else:
                r_input = r_real

            state, info = self.model.observe_step(state, r_input, c=None)

            h_list.append(state.h)
            z_list.append(state.z)
            prior_list.append(info["prior_logits"])
            post_list.append(info["posterior_logits"])

        h_seq = torch.stack(h_list, dim=1)  # (B, T, h_dim)
        z_seq = torch.stack(z_list, dim=1)  # (B, T, z_cat, z_cls)
        prior_logits = torch.stack(prior_list, dim=1)
        post_logits = torch.stack(post_list, dim=1)

        z_flat = z_seq.reshape(B, T, -1)  # (B, T, z_dim)
        state_seq = torch.cat([h_seq, z_flat], dim=-1)  # (B, T, state_dim)

        return {
            "h_seq": h_seq,
            "z_seq": z_seq,
            "prior_logits": prior_logits,
            "posterior_logits": post_logits,
            "state_seq": state_seq,
            "n_replaced": n_replaced,
        }

    def train_step(self, batch: torch.Tensor, epoch: int = 0) -> Dict[str, float]:
        """Single training step with scheduled sampling.

        At each timestep during the sequence, with probability p_replace
        (linearly annealed from 0 to scheduled_sampling_max), the real r_t
        is replaced with the model's own prediction (detached mean). This
        closes the train-test gap that causes rollout correlation death.

        Args:
            batch: (B, T, r_dim) — r_t sequences.
            epoch: Current epoch (0-indexed), used for scheduled sampling schedule.

        Returns:
            Dict of loss components (as Python floats).
        """
        self.model.train()
        cfg = self.config
        B, T, r_dim = batch.shape

        # Update Gumbel temperature
        tau = get_gumbel_tau(
            self.global_step,
            cfg.gumbel_tau,
            cfg.gumbel_tau_min,
            cfg.gumbel_anneal_steps,
        )
        self.model.set_gumbel_tau(tau)

        # Compute scheduled sampling probability
        p_replace = self._get_p_replace(epoch)

        # Forward pass with scheduled sampling
        with torch.amp.autocast("cuda", dtype=self.amp_dtype, enabled=cfg.fp16):
            if p_replace > 0.0:
                obs_result = self._observe_with_scheduled_sampling(batch, p_replace)
            else:
                # No replacement — use fast batched observe
                obs_result = self.model.observe_sequence(batch)
                obs_result["n_replaced"] = 0

            # Predict r_{t+1} from states at t (use states 0..T-2 to predict r at 1..T-1)
            state_seq = obs_result["state_seq"][:, :-1]  # (B, T-1, state_dim)
            r_target = batch[:, 1:]  # (B, T-1, r_dim)

            r_pred_mean, r_pred_std = self.model.predict_r_from_combined(state_seq)

            # Compute loss
            loss_dict = self.criterion(
                r_pred_mean=r_pred_mean,
                r_pred_std=r_pred_std,
                r_target=r_target,
                posterior_logits=obs_result["posterior_logits"][:, :-1],
                prior_logits=obs_result["prior_logits"][:, :-1],
            )
            total_loss = loss_dict["total"]

        # Backward pass
        self.optimizer.zero_grad()
        self.scaler.scale(total_loss).backward()
        self.scaler.unscale_(self.optimizer)
        nn.utils.clip_grad_norm_(self.model.parameters(), cfg.grad_clip)
        self.scaler.step(self.optimizer)
        self.scaler.update()
        self.scheduler.step()

        self.global_step += 1

        # Return losses as floats (include scheduled sampling stats)
        result = {k: v.item() if isinstance(v, torch.Tensor) else v for k, v in loss_dict.items()}
        result["p_replace"] = p_replace
        result["n_replaced"] = obs_result["n_replaced"]
        return result

    @torch.no_grad()
    def validate(self) -> Dict[str, float]:
        """Run validation over the full validation set.

        Returns:
            Dict of averaged validation metrics.
        """
        self.model.eval()
        cfg = self.config

        n_batches = max(len(self.val_data) // cfg.batch_size, 1)
        total_metrics: Dict[str, float] = {}

        for i in range(n_batches):
            batch = self._sample_batch(self.val_data, cfg.batch_size)
            B, T, r_dim = batch.shape

            obs_result = self.model.observe_sequence(batch)
            state_seq = obs_result["state_seq"][:, :-1]
            r_target = batch[:, 1:]

            r_pred_mean, r_pred_std = self.model.predict_r_from_combined(state_seq)

            loss_dict = self.criterion(
                r_pred_mean=r_pred_mean,
                r_pred_std=r_pred_std,
                r_target=r_target,
                posterior_logits=obs_result["posterior_logits"][:, :-1],
                prior_logits=obs_result["prior_logits"][:, :-1],
            )

            for k, v in loss_dict.items():
                val = v.item() if isinstance(v, torch.Tensor) else v
                total_metrics[k] = total_metrics.get(k, 0.0) + val

        # Average
        for k in total_metrics:
            total_metrics[k] /= n_batches

        return total_metrics

    def train(self) -> Dict[str, Any]:
        """Full training loop.

        Returns:
            Dict with training history and final metrics.
        """
        seed_everything(self.config.seed)
        cfg = self.config

        self._init_wandb()

        history: Dict[str, List[float]] = {
            "train_loss": [],
            "val_loss": [],
            "kl_raw": [],
            "recon_mse": [],
            "gumbel_tau": [],
        }

        logger.info("Starting world model training")
        logger.info("Model parameters: %s", self.model.count_parameters())
        logger.info("Train sequences: %d, Val sequences: %d", len(self.train_data), len(self.val_data))

        steps_per_epoch = max(len(self.train_data) // cfg.batch_size, 1)

        for epoch in range(cfg.max_epochs):
            epoch_losses: Dict[str, float] = {}
            epoch_start = time.time()

            for step_in_epoch in range(steps_per_epoch):
                batch = self._sample_batch(self.train_data, cfg.batch_size)
                step_losses = self.train_step(batch, epoch=epoch)

                for k, v in step_losses.items():
                    epoch_losses[k] = epoch_losses.get(k, 0.0) + v

            # Average epoch losses
            for k in epoch_losses:
                epoch_losses[k] /= steps_per_epoch

            # Validation
            val_metrics = self.validate()
            val_loss = val_metrics["total"]

            epoch_time = time.time() - epoch_start
            tau = get_gumbel_tau(
                self.global_step, cfg.gumbel_tau, cfg.gumbel_tau_min, cfg.gumbel_anneal_steps
            )

            # Log
            logger.info(
                "Epoch %d/%d | train_loss=%.4f | val_loss=%.4f | "
                "kl_raw=%.4f | recon_mse=%.4f | tau=%.4f | %.1fs",
                epoch + 1, cfg.max_epochs,
                epoch_losses.get("total", 0),
                val_loss,
                val_metrics.get("kl_raw", 0),
                val_metrics.get("recon_mse", 0),
                tau,
                epoch_time,
            )

            history["train_loss"].append(epoch_losses.get("total", 0))
            history["val_loss"].append(val_loss)
            history["kl_raw"].append(val_metrics.get("kl_raw", 0))
            history["recon_mse"].append(val_metrics.get("recon_mse", 0))
            history["gumbel_tau"].append(tau)

            # wandb logging
            self._log_wandb(
                {
                    "train/total_loss": epoch_losses.get("total", 0),
                    "train/recon_loss": epoch_losses.get("reconstruction", 0),
                    "train/kl_loss": epoch_losses.get("kl", 0),
                    "train/kl_raw": epoch_losses.get("kl_raw", 0),
                    "train/kl_dynamics": epoch_losses.get("kl_dynamics", 0),
                    "train/kl_representation": epoch_losses.get("kl_representation", 0),
                    "train/recon_mse": epoch_losses.get("recon_mse", 0),
                    "val/total_loss": val_loss,
                    "val/recon_loss": val_metrics.get("reconstruction", 0),
                    "val/kl_loss": val_metrics.get("kl", 0),
                    "val/kl_raw": val_metrics.get("kl_raw", 0),
                    "val/recon_mse": val_metrics.get("recon_mse", 0),
                    "gumbel_tau": tau,
                    "lr": self.optimizer.param_groups[0]["lr"],
                    "epoch": epoch + 1,
                    "scheduled_sampling/p_replace": epoch_losses.get("p_replace", 0),
                    "scheduled_sampling/n_replaced": epoch_losses.get("n_replaced", 0),
                },
                step=self.global_step,
            )

            # Rollout validation
            if (epoch + 1) % cfg.rollout_eval_every == 0 and len(self.val_data) > 0:
                min_len = 10 + cfg.rollout_steps
                if self.val_data.shape[1] >= min_len:
                    rollout_metrics = evaluate_rollouts(
                        self.model,
                        self.val_data,
                        n_context=10,
                        n_rollout=cfg.rollout_steps,
                        n_samples=min(cfg.n_rollout_samples, len(self.val_data)),
                    )
                    logger.info(
                        "Rollout eval: MSE=%.4f, Corr=%.4f, Gate=%s",
                        rollout_metrics.representation_mse or 0,
                        rollout_metrics.representation_correlation or 0,
                        "PASS" if rollout_metrics.passes_gate() else "FAIL",
                    )
                    self._log_wandb(
                        {f"rollout/{k}": v for k, v in rollout_metrics.to_dict().items() if v is not None},
                        step=self.global_step,
                    )
                    if cfg.require_rollout_gate and not rollout_metrics.passes_gate():
                        raise RuntimeError(
                            "Rollout gate failed. The current validation path does not "
                            "yet provide all required decoded execution metrics, so "
                            "training stops instead of certifying an incomplete gate."
                        )

            # Checkpointing and early stopping
            if val_loss < self.best_val_loss:
                self.best_val_loss = val_loss
                self.patience_counter = 0
                self._save_checkpoint("best")
            else:
                self.patience_counter += 1

            if self.patience_counter >= cfg.patience:
                logger.info("Early stopping after %d epochs without improvement.", cfg.patience)
                break

            # Periodic checkpoint
            if (epoch + 1) % 10 == 0:
                self._save_checkpoint(f"epoch_{epoch + 1}")

        # Save final
        self._save_checkpoint("final")

        return {
            "history": history,
            "best_val_loss": self.best_val_loss,
            "total_epochs": epoch + 1,
            "global_steps": self.global_step,
        }

    def _save_checkpoint(self, tag: str) -> None:
        """Save model checkpoint."""
        path = self.checkpoint_dir / f"world_model_{tag}.pt"
        torch.save(
            {
                "model_state_dict": self.model.state_dict(),
                "optimizer_state_dict": self.optimizer.state_dict(),
                "scheduler_state_dict": self.scheduler.state_dict(),
                "global_step": self.global_step,
                "best_val_loss": self.best_val_loss,
                "config": self.config.model.to_dict(),
            },
            path,
        )
        logger.info("Saved checkpoint: %s", path)

    def load_checkpoint(self, tag: str) -> None:
        """Load model checkpoint."""
        path = self.checkpoint_dir / f"world_model_{tag}.pt"
        checkpoint = torch.load(path, map_location=self.device)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        self.scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        self.global_step = checkpoint["global_step"]
        self.best_val_loss = checkpoint["best_val_loss"]
        logger.info("Loaded checkpoint: %s (step %d)", path, self.global_step)
